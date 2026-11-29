#define FLASH_NAMESPACE sm80_energon_prefill_r166
#include <climits>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "../fixed_training_dispatch.cuh"
#include "flash.h"
#include "qdq_checks.h"
#include "qdq_fwd_kernel.h"

namespace FLASH_NAMESPACE {
struct Qdq256Params : public FLASH_NAMESPACE::Flash_fwd_params {
  int sm_count;
  const float *q_scale, *k_scale, *v_scale;
  float *output_f32, *history;
};

template <int BM, int NW, bool CAUSAL, bool Packed>
__global__ void qdq256_forward_kernel(const Qdq256Params input) {
  if (!fixed_training_uses_native(input.cu_seqlens_q, input.seqused_k, input.b,
                                  input.h, input.sm_count))
    return;
  Qdq256Params params = input;
  params.history = nullptr;
  params.output_f32 = nullptr;
  params.unpadded_lse = true;
  params.seqlenq_ngroups_swapped = false;
  params.p_dropout = params.rp_dropout = 1.f;
  params.page_block_size = 16;
  params.d = params.d_rounded = 256;

  if constexpr (Packed) {
    params.h = 8;
    params.h_k = 1;
    params.h_h_k_ratio = 8;
    params.k_batch_stride = params.v_batch_stride = 8192;
    params.k_row_stride = params.v_row_stride = 512;
    // The single KV head has index zero for every query head.
    params.k_head_stride = params.v_head_stride = 0;
  }

  params.scale_softmax = __fmul_rn(__fmul_rn(*params.q_scale, *params.k_scale),
                                   params.scale_softmax);
  params.scale_softmax_log2 = params.scale_softmax * float(M_LOG2E);
  using Traits = Flash_fwd_kernel_traits<256, BM, 128, NW, true, true,
                                         cutlass::bfloat16_t>;
  // Group heads for K/V cache reuse and issue the longest causal rows first.
  const int bidb = blockIdx.z;
  const int bidh = blockIdx.x;
  const int m = (params.seqlen_q + BM - 1) / BM - 1 - blockIdx.y;
  FLASH_NAMESPACE::compute_qdq256_attn_1rowblock<
      Traits, false, CAUSAL, false, false, false, true, false, false>(
      params, bidb, bidh, m);
}

template <int BM, int NW, bool CAUSAL>
void launch_qdq256(const Qdq256Params& params, cudaStream_t stream) {
  using Traits = Flash_fwd_kernel_traits<256, BM, 128, NW, true, true,
                                         cutlass::bfloat16_t>;
  constexpr int shared_bytes = Traits::kSmemSize + 128 * 256;
  static_assert(shared_bytes <= 163840);
  const bool packed = params.h == 8 && params.h_k == 1 &&
                      params.k_batch_stride == 8192 &&
                      params.v_batch_stride == 8192 &&
                      params.k_row_stride == 512 && params.v_row_stride == 512;
  auto fn = packed ? qdq256_forward_kernel<BM, NW, CAUSAL, true>
                   : qdq256_forward_kernel<BM, NW, CAUSAL, false>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      fn, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  dim3 grid(params.h, (params.seqlen_q + BM - 1) / BM, params.b);
  fn<<<grid, NW * 32, shared_bytes, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm80_paged_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu,
                        at::Tensor lengths, at::Tensor table, at::Tensor qs,
                        at::Tensor ks, at::Tensor vs, at::Tensor out,
                        at::Tensor lse, int maxq) {
  c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == 256 &&
              q.dtype() == at::kBFloat16);
  for (const auto& t : {k, v, cu, lengths, table, qs, ks, vs, out, lse})
    TORCH_CHECK(t.device() == q.device());
  TORCH_CHECK(k.dim() == 4 && k.size(1) == 16 && k.size(3) == 256 &&
              k.size(2) > 0 && q.size(1) % k.size(2) == 0);
  TORCH_CHECK(k.dtype() == at::kByte && v.dtype() == at::kByte &&
              k.sizes() == v.sizes());
  for (const auto& t : {k, v}) {
    TORCH_CHECK(t.stride(3) == 1 && uintptr_t(t.data_ptr()) % 8 == 0);
    for (int i = 0; i < 3; ++i) TORCH_CHECK(t.stride(i) % 8 == 0);
  }
  TORCH_CHECK(q.sizes() == out.sizes() && q.dtype() == out.dtype());
  for (const auto& t : {q, out})
    TORCH_CHECK(t.stride(2) == 1 && uintptr_t(t.data_ptr()) % 16 == 0 &&
                t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0);
  for (const auto& t : {qs, ks, vs})
    TORCH_CHECK(t.numel() == 1 && t.dtype() == at::kFloat);
  for (const auto& t : {cu, lengths})
    TORCH_CHECK(t.dim() == 1 && t.is_contiguous() && t.dtype() == at::kInt);
  TORCH_CHECK(table.dim() == 2 && table.dtype() == at::kInt &&
              table.stride(1) == 1 && table.size(1) > 0);
  TORCH_CHECK(lengths.numel() == table.size(0) &&
              cu.numel() == lengths.numel() + 1);
  TORCH_CHECK(lse.dtype() == at::kFloat && lse.is_contiguous() &&
              lse.dim() == 2 && lse.size(0) == q.size(1) &&
              lse.size(1) == q.size(0));
  TORCH_CHECK(maxq > 0 && maxq <= 64 * 65535 && table.size(0) > 0 &&
              table.size(0) <= 65535);
  Qdq256Params p{};
  p.sm_count =
      at::cuda::getDeviceProperties(q.get_device())->multiProcessorCount;
  p.q_ptr = q.data_ptr();
  p.k_ptr = k.data_ptr();
  p.v_ptr = v.data_ptr();
  p.o_ptr = out.data_ptr();
  p.q_scale = qs.data_ptr<float>();
  p.k_scale = ks.data_ptr<float>();
  p.v_scale = vs.data_ptr<float>();
  p.softmax_lse_ptr = lse.data_ptr();
  p.h = q.size(1);
  p.h_k = k.size(2);
  p.h_h_k_ratio = p.h / p.h_k;
  p.d = p.d_rounded = 256;
  p.b = lengths.numel();
  p.seqlen_q = maxq;
  p.total_q = q.size(0);
  p.seqlen_k = table.size(1) * 16;
  p.q_row_stride = q.stride(0);
  p.q_head_stride = q.stride(1);
  p.o_row_stride = out.stride(0);
  p.o_head_stride = out.stride(1);
  p.k_batch_stride = k.stride(0);
  p.k_row_stride = k.stride(1);
  p.k_head_stride = k.stride(2);
  p.v_batch_stride = v.stride(0);
  p.v_row_stride = v.stride(1);
  p.v_head_stride = v.stride(2);
  p.cu_seqlens_q = cu.data_ptr<int>();
  p.seqused_k = lengths.data_ptr<int>();
  p.block_table = table.data_ptr<int>();
  p.block_table_batch_stride = table.stride(0);
  p.page_block_size = 16;
  p.unpadded_lse = true;
  p.scale_softmax = 0.0625f;
  p.is_bf16 = true;
  p.is_causal = true;
  p.window_size_left = -1;
  p.window_size_right = 0;
  p.p_dropout = p.rp_dropout = 1.f;
  if (q.numel())
    launch_qdq256<128, 8, true>(p, at::cuda::getCurrentCUDAStream());
}
}  // namespace FLASH_NAMESPACE

namespace vllm::energon_prefill_r166_prefill_training_tp8_prefill {
void paged_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu,
                   at::Tensor lengths, at::Tensor table, at::Tensor qs,
                   at::Tensor ks, at::Tensor vs, at::Tensor out, at::Tensor lse,
                   int64_t max_q) {
  TORCH_CHECK(max_q > 0 && max_q <= INT_MAX);
  sm80_energon_prefill_r166::sm80_paged_forward(q, k, v, cu, lengths, table, qs,
                                                ks, vs, out, lse, max_q);
}
}  // namespace vllm::energon_prefill_r166_prefill_training_tp8_prefill
