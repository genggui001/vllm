#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "core/registration.h"

namespace {
__global__ void store_page(const __nv_bfloat16* k, const __nv_bfloat16* v,
                           const int64_t* slots, uint8_t* cache,
                           const float* ks, const float* vs, int64_t k_stride,
                           int64_t v_stride, int64_t page_stride,
                           int64_t row_stride, int64_t pages) {
  const int token = blockIdx.x;
  const int col = threadIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0 || slot / 16 >= pages) return;
  uint8_t* page = cache + (slot / 16) * page_stride;
  const int row = slot % 16;
  const float key = __bfloat162float(k[token * k_stride + col]);
  const float value = __bfloat162float(v[token * v_stride + col]);
  page[row * row_stride + col] =
      __nv_cvt_float_to_fp8(__fdiv_rn(key, *ks), __NV_SATFINITE, __NV_E4M3);
  // Keep all K bytes in place. The 32 eight-byte V vectors per token are
  // ordered by vector, then token, within the V half of this same page.
  const int physical_row = col / 16;
  const int physical_col = ((col / 8) % 2) * 128 + row * 8 + col % 8;
  page[physical_row * row_stride + 256 + physical_col] =
      __nv_cvt_float_to_fp8(__fdiv_rn(value, *vs), __NV_SATFINITE, __NV_E4M3);
}

void write_page(at::Tensor k, at::Tensor v, at::Tensor bank, at::Tensor slots,
                at::Tensor ks, at::Tensor vs) {
  TORCH_CHECK(k.is_cuda());
  const c10::cuda::CUDAGuard guard(k.device());
  for (const auto& t : {v, bank, slots, ks, vs})
    TORCH_CHECK(t.device() == k.device());
  TORCH_CHECK(k.dim() == 3 && k.size(1) == 1 && k.size(2) == 256 &&
              k.sizes() == v.sizes());
  TORCH_CHECK(k.scalar_type() == at::kBFloat16 &&
              v.scalar_type() == at::kBFloat16);
  TORCH_CHECK(k.stride(2) == 1 && v.stride(2) == 1);
  TORCH_CHECK(bank.scalar_type() == at::kByte && bank.dim() == 4 &&
              bank.size(1) == 1 && bank.size(2) == 16 && bank.size(3) == 512 &&
              bank.stride(3) == 1 && bank.stride(2) >= 512 &&
              bank.stride(0) >= 16 * bank.stride(2));
  TORCH_CHECK(ks.scalar_type() == at::kFloat &&
              vs.scalar_type() == at::kFloat && ks.numel() == 1 &&
              vs.numel() == 1);
  TORCH_CHECK(slots.scalar_type() == at::kLong && slots.dim() == 1 &&
              slots.is_contiguous() && slots.size(0) <= k.size(0) &&
              slots.size(0) <= INT_MAX);
  if (slots.numel() == 0) return;
  store_page<<<slots.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
      slots.data_ptr<int64_t>(), bank.data_ptr<uint8_t>(), ks.data_ptr<float>(),
      vs.data_ptr<float>(), k.stride(0), v.stride(0), bank.stride(0),
      bank.stride(2), bank.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
  m.def(
      "write(Tensor k, Tensor v, Tensor(a!) bank, Tensor slots, Tensor ks, "
      "Tensor vs) -> ()");
}
TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, m) {
  m.impl("write", &write_page);
}
REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
