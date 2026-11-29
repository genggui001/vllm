#define FLASH_NAMESPACE energon_decode_r169_sm80_qdq_fixed_r40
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
  int sm_count, score_stride, score_tile;
  float *scores, *factors;
  int factor_stride;
  const float *q_scale, *k_scale, *v_scale;
  float *output_f32, *history;
};

#include "short_query_pv.cuh"
#include "cooperative_column_pv.cuh"
#include "generic_short_denominator.cuh"
#include "rounded_probability_tail.cuh"
#include "overlap_denominator_and_pv.cuh"
#include "async_value_probability_staging.cuh"
#include "warp_staged_single_pv.cuh"

template <bool Paired>
__global__ void paired_head_single_denominator_and_pv(const Qdq256Params p) {
  if (blockIdx.x < p.seqlen_q) {
    if (threadIdx.x < 32) async_overlap_denominator(p);
  } else {
    const int batch = blockIdx.z, first = p.cu_seqlens_q[batch],
              count = p.cu_seqlens_q[batch + 1] - first;
    const int length = p.seqused_k[batch];
    if (count && length > 0 && length <= p.score_stride &&
        can_prefetch_rounded_probabilities(p, length)) {
      if constexpr (Paired) {
        if ((blockIdx.y & 1) == 0) warp_staged_single_pv<2>(p, first, length);
      } else {
        warp_staged_single_pv<1>(p, first, length);
      }
    } else {
      overlap_raw_pv(p);
    }
  }
}
#include "parallel_training_softmax.cuh"
#include "head_packed_scores.cuh"
template <int BM, int NW, bool CAUSAL, bool StoreScores>
__global__ void qdq256_forward_kernel(const Qdq256Params input) {
  if (input.seqused_k[blockIdx.z] > input.score_stride ||
      input.seqused_k[blockIdx.z] <= 0)
    return;
  if (!fixed_training_uses_native(input.cu_seqlens_q, input.seqused_k, input.b,
                                  input.h, input.sm_count))
    return;
  Qdq256Params params = input;
  params.scale_softmax = __fmul_rn(__fmul_rn(*params.q_scale, *params.k_scale),
                                   params.scale_softmax);
  params.scale_softmax_log2 = params.scale_softmax * float(M_LOG2E);
  using Traits = Flash_fwd_kernel_traits<256, BM, 128, NW, false, false,
                                         cutlass::bfloat16_t>;
  // Group heads for K/V cache reuse and issue the longest causal rows first.
  const int bidb = blockIdx.z;
  const int bidh = blockIdx.x;
  const int m = 0;
  const int tiles = (params.seqused_k[bidb] + 127) / 128;
  for (int t = blockIdx.y; t < tiles; t += gridDim.y) {
    params.score_tile = t;
    FLASH_NAMESPACE::compute_qdq256_attn_1rowblock<Traits, false, CAUSAL, false,
                                                   false, false, true, false,
                                                   false, StoreScores>(
        params, bidb, bidh, m);
    __syncthreads();
  }
}

template <int BM, int NW, bool CAUSAL>
void launch_qdq256(const Qdq256Params& params, cudaStream_t stream) {
  using Traits = Flash_fwd_kernel_traits<256, BM, 128, NW, false, false,
                                         cutlass::bfloat16_t>;
  if (params.h == 8 && params.h_k == 1) {
    head_packed_scores<<<dim3(std::min(512, (params.score_stride + 127) / 128),
                              1, params.b),
                         256, 0, stream>>>(params);
  } else {
    auto writer = qdq256_forward_kernel<BM, NW, CAUSAL, true>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        writer, cudaFuncAttributeMaxDynamicSharedMemorySize,
        Traits::kSmemSize));
    writer<<<dim3(params.h, std::min(64, (params.score_stride + 127) / 128),
                  params.b),
             NW * 32, Traits::kSmemSize, stream>>>(params);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  tile_probabilities<<<dim3(std::min(64, (params.score_stride + 127) / 128),
                            params.h * params.seqlen_q, params.b),
                       128, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if ((params.score_stride + 127) / 128 >= 256) {
    const bool pair_aligned =
        (reinterpret_cast<uintptr_t>(params.scores) & 7u) == 0 &&
        (params.score_stride & 1) == 0;
    if (pair_aligned && params.seqlen_q == 4 && params.h == 8 &&
        params.h_k == 1) {
      async_denominator_and_pv<4, false>
          <<<dim3(params.seqlen_q + 32, params.h, params.b), 128, 0, stream>>>(
              params);
    } else if (pair_aligned && params.seqlen_q == 1) {
      if (params.h == 8 && params.h_k == 1) {
        paired_head_single_denominator_and_pv<true>
            <<<dim3(params.seqlen_q + 32, params.h, params.b), 128, 0,
               stream>>>(params);
      } else {
        paired_head_single_denominator_and_pv<false>
            <<<dim3(params.seqlen_q + 32, params.h, params.b), 128, 0,
               stream>>>(params);
      }
    } else {
      denominator_and_pv<<<dim3(params.seqlen_q + 32, params.h, params.b), 128,
                           0, stream>>>(params);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    normalize_raw_pv<<<dim3(params.h, params.seqlen_q, params.b), 128, 0,
                       stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  ordered_denominator<<<dim3(params.h, params.seqlen_q, params.b), 32, 0,
                        stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  cooperative_column_pv<<<dim3(32, params.h, params.b), 128, 0, stream>>>(
      params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm80_paged_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu,
                        at::Tensor lengths, at::Tensor table, at::Tensor qs,
                        at::Tensor ks, at::Tensor vs, at::Tensor out,
                        at::Tensor lse, int maxq, at::Tensor scores,
                        at::Tensor factors) {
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
  TORCH_CHECK(lengths.numel() >= 1 && lengths.numel() <= 128 &&
              q.size(0) <= 512 && q.size(1) == 8 && k.size(2) == 1);
  TORCH_CHECK(maxq <= 4 && scores.device() == q.device() &&
              scores.scalar_type() == at::kFloat && scores.is_contiguous());
  TORCH_CHECK(scores.dim() == 3 && scores.size(0) == q.size(0) &&
              scores.size(1) == q.size(1) && scores.size(2) > 0 &&
              scores.size(2) <= table.size(1) * 16);
  TORCH_CHECK(scores.nbytes() <= 1024LL * 1024 * 1024 &&
              scores.size(2) <= 262144);
  Qdq256Params p{};
  p.scores = scores.data_ptr<float>();
  p.score_stride = scores.size(2);
  TORCH_CHECK(factors.device() == q.device() &&
              factors.scalar_type() == at::kFloat && factors.is_contiguous());
  TORCH_CHECK(factors.dim() == 3 && factors.size(0) == q.size(0) &&
              factors.size(1) == q.size(1) &&
              factors.size(2) == 2 * ((scores.size(2) + 127) / 128) + 1);
  TORCH_CHECK(scores.nbytes() + factors.nbytes() <= 1024LL * 1024 * 1024);
  p.factors = factors.data_ptr<float>();
  p.factor_stride = factors.size(2);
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
    launch_qdq256<64, 4, true>(p, at::cuda::getCurrentCUDAStream());
}
}  // namespace FLASH_NAMESPACE

namespace vllm::energon_decode_r169_tp8_r93 {
void paged_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu,
                   at::Tensor lengths, at::Tensor table, at::Tensor qs,
                   at::Tensor ks, at::Tensor vs, at::Tensor out, at::Tensor lse,
                   int64_t max_q, at::Tensor scores, at::Tensor factors) {
  TORCH_CHECK(max_q > 0 && max_q <= INT_MAX);
  energon_decode_r169_sm80_qdq_fixed_r40::sm80_paged_forward(
      q, k, v, cu, lengths, table, qs, ks, vs, out, lse, max_q, scores,
      factors);
}
}  // namespace vllm::energon_decode_r169_tp8_r93
