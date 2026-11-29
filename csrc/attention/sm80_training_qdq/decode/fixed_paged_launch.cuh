#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>

void energon_decode_r169_tp8_r93_generic_outside_scratch(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu, at::Tensor lengths,
    at::Tensor table, at::Tensor qs, at::Tensor ks, at::Tensor vs,
    at::Tensor out, at::Tensor lse, int64_t max_q, int64_t width) {
  TORCH_CHECK(q.is_cuda());
  c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 8 && q.size(2) == 256 &&
              q.scalar_type() == at::kBFloat16);
  for (const auto& t : {k, v, cu, lengths, table, qs, ks, vs, out, lse})
    TORCH_CHECK(t.device() == q.device());
  TORCH_CHECK(k.dim() == 4 && k.size(1) > 0 && k.size(2) == 1 &&
              k.size(3) == 256);
  TORCH_CHECK(k.scalar_type() == at::kByte && v.scalar_type() == at::kByte &&
              k.sizes() == v.sizes());
  TORCH_CHECK(k.strides() == v.strides() && k.stride(3) == 1 &&
              k.stride(0) % 8 == 0 && k.stride(1) % 8 == 0);
  TORCH_CHECK(uintptr_t(k.data_ptr()) % 8 == 0 &&
              uintptr_t(v.data_ptr()) % 8 == 0);
  TORCH_CHECK(q.stride(2) == 1 && q.stride(0) % 8 == 0 &&
              q.stride(1) % 8 == 0 && uintptr_t(q.data_ptr()) % 16 == 0);
  TORCH_CHECK(q.sizes() == out.sizes() && q.dtype() == out.dtype() &&
              out.is_contiguous());
  for (const auto& s : {qs, ks, vs})
    TORCH_CHECK(s.numel() == 1 && s.scalar_type() == at::kFloat);
  for (const auto& t : {cu, lengths})
    TORCH_CHECK(t.dim() == 1 && t.is_contiguous() &&
                t.scalar_type() == at::kInt);
  TORCH_CHECK(table.dim() == 2 && table.scalar_type() == at::kInt &&
              table.stride(1) == 1 && table.size(1) > 0);
  TORCH_CHECK(table.size(0) == lengths.numel() &&
              cu.numel() == lengths.numel() + 1);
  TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
              lse.dim() == 2 && lse.size(0) == 8 && lse.size(1) == q.size(0));
  TORCH_CHECK(max_q > 0 && max_q <= INT_MAX - 32 && table.size(0) <= 65535 &&
              q.size(0) <= INT_MAX && table.size(1) <= INT_MAX / k.size(1));
  if (!q.numel()) return;
  FixedPagedParams p{};
  p.scratch_width = width;
  p.q = q.data_ptr();
  p.k = k.data_ptr();
  p.v = v.data_ptr();
  p.out = out.data_ptr();
  p.lse = lse.data_ptr<float>();
  p.qs = qs.data_ptr<float>();
  p.ks = ks.data_ptr<float>();
  p.vs = vs.data_ptr<float>();
  p.cq = cu.data_ptr<int>();
  p.lengths = lengths.data_ptr<int>();
  p.table = table.data_ptr<int>();
  p.table_stride = table.stride(0);
  p.page_size = k.size(1);
  p.kv_page = k.stride(0);
  p.kv_row = k.stride(1);
  p.q_row = q.stride(0);
  p.q_head = q.stride(1);
  p.tq = q.size(0);
  p.hq = 8;
  p.hk = 1;
  p.d = 256;
  p.sm_count =
      at::cuda::getDeviceProperties(q.get_device())->multiProcessorCount;
  p.maxq = max_q;
  p.maxk = table.size(1) * k.size(1);
  p.batch = table.size(0);
  p.ln = 128;
  p.wl = -1;
  p.wr = 0;
  p.causal = true;
  p.scale = 0.0625f;
  auto status = launch_fwd<256, false, false, 128, true>(
      p, at::cuda::getCurrentCUDAStream());
  C10_CUDA_CHECK(status);
}
