#include <cutlass/numeric_types.h>

#include "flash_fwd_sm80_fp8_kernel.h"
#include "cuda_check.h"
#include "hardware_info.h"
#include "static_switch.h"

namespace FLASH_NAMESPACE {

template <bool Unpack>
__global__ void sm80_mtp_gqa_pack_kernel(const Sm80MtpGqaPacking args) {
  const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (!Unpack) {
    if (index <= args.batch) args.packed_cu[index] = args.cu[index] * 2;
  }
  if (index >= args.tokens * args.heads * 32) return;
  const int64_t vector = index % 32;
  const int64_t head = (index / 32) % args.heads;
  const int64_t token = index / (32 * args.heads);
  const int64_t packed_token = token * 2 + (head & 1);
  const int64_t kv_head = head >> 1;
  const int64_t packed_offset =
      (packed_token * (args.heads / 2) + kv_head) * 256 + vector * 8;
  const bool valid = token < args.cu[args.batch];
  if (valid && args.max_query_len) {
    // upper_bound handles arbitrary ordering and repeated offsets (empty
    // Graph rows). No host copy or assumption of a contiguous decode prefix.
    int lo = 0, hi = args.batch;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (args.cu[mid + 1] <= token)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (args.cu[lo + 1] - args.cu[lo] > args.max_query_len) return;
  }
  if constexpr (Unpack) {
    const uint4 value =
        valid
            ? *reinterpret_cast<const uint4*>(
                  static_cast<const uint16_t*>(args.packed_out) + packed_offset)
            : uint4{};
    *reinterpret_cast<uint4*>(static_cast<uint16_t*>(args.out) +
                              token * args.o_row_stride +
                              head * args.o_head_stride + vector * 8) = value;
    if (args.lse && vector == 0) {
      args.lse[head * args.tokens + token] =
          valid ? args.packed_lse[kv_head * args.tokens * 2 + packed_token]
                : INFINITY;
    }
  } else {
    const uint4 value = valid ? *reinterpret_cast<const uint4*>(
                                    static_cast<const uint16_t*>(args.q) +
                                    token * args.q_row_stride +
                                    head * args.q_head_stride + vector * 8)
                              : uint4{};
    *reinterpret_cast<uint4*>(static_cast<uint16_t*>(args.packed_q) +
                              packed_offset) = value;
  }
}

void run_sm80_mtp_gqa_packing(const Sm80MtpGqaPacking& args, bool unpack,
                              cudaStream_t stream) {
  int64_t items = args.tokens * args.heads * 32;
  if (!unpack && items < args.batch + 1) items = args.batch + 1;
  if (items == 0) return;
  const int blocks = (items + 127) / 128;
  if (unpack) {
    sm80_mtp_gqa_pack_kernel<true><<<blocks, 128, 0, stream>>>(args);
  } else {
    sm80_mtp_gqa_pack_kernel<false><<<blocks, 128, 0, stream>>>(args);
  }
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
}

using Sm80Fp8Traits =
    Flash_fwd_kernel_traits<256, 64, 64, 4, true, true, cutlass::bfloat16_t>;

// Each warp preserves FA2's complete score/softmax reduction, while owning
// a partition of the output columns. K/V loading uses the entire CTA.
template <int NWarps>
struct Sm80Fp8DecodeTraitsBase
    : Flash_fwd_kernel_traits<256, 16, 64, NWarps, true, true,
                              cutlass::bfloat16_t> {
  using Base = Flash_kernel_traits<256, 16, 64, NWarps, cutlass::bfloat16_t>;
  using TiledMma =
      cute::TiledMMA<typename Base::MMA_Atom_Arch,
                     cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>,
                     cute::Tile<cute::_16, cute::_16, cute::_16>>;
};

using Sm80Fp8DecodeTraits = Sm80Fp8DecodeTraitsBase<4>;
using Sm80Fp8CompactDecodeTraits = Sm80Fp8DecodeTraitsBase<2>;

__global__ void flash_fwd_sm80_fp8_kernel(
    const Flash_fwd_sm80_fp8_params params) {
  compute_attn_sm80_fp8<Sm80Fp8Traits, false, true>(params);
}

__global__ void flash_fwd_sm80_fp8_unaligned_kernel(
    const Flash_fwd_sm80_fp8_params params) {
  compute_attn_sm80_fp8<Sm80Fp8Traits>(params);
}

__global__ __launch_bounds__(
    Sm80Fp8CompactDecodeTraits::kNThreads,
    3) void flash_decode_sm80_fp8_kernel(const Flash_fwd_sm80_fp8_params
                                             params) {
  compute_attn_sm80_fp8<Sm80Fp8CompactDecodeTraits, true, true, true>(params);
}

__global__ void flash_decode_sm80_fp8_small_grid_kernel(
    const Flash_fwd_sm80_fp8_params params) {
  compute_attn_sm80_fp8<Sm80Fp8DecodeTraits, true, true>(params);
}

void run_mha_fwd_sm80_fp8(Flash_fwd_sm80_fp8_params& params,
                          cudaStream_t stream) {
  // Retain the original eight-byte loader for KV views that cannot use
  // sixteen-byte cp.async transfers. The backend's normal cache is aligned.
  const uint64_t kv_alignment = reinterpret_cast<uintptr_t>(params.k_ptr) |
                                reinterpret_cast<uintptr_t>(params.v_ptr) |
                                params.k_batch_stride | params.k_row_stride |
                                params.k_head_stride | params.v_batch_stride |
                                params.v_row_stride | params.v_head_stride;
  if ((kv_alignment & 15U) != 0) {
    constexpr size_t fallback_smem_size =
        Sm80Fp8Traits::kSmemSize + 2 * 256 * sizeof(cutlass::bfloat16_t);
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        flash_fwd_sm80_fp8_unaligned_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, fallback_smem_size));
    const dim3 fallback_grid(
        (params.seqlen_q + Sm80Fp8Traits::kBlockM - 1) / Sm80Fp8Traits::kBlockM,
        params.b, params.h);
    flash_fwd_sm80_fp8_unaligned_kernel<<<
        fallback_grid, Sm80Fp8Traits::kNThreads, fallback_smem_size, stream>>>(
        params);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (params.seqlen_q <= 16) {
    // For smaller grids, spills cost more than the extra CTA residency.
    // Retain separate raw K/V buffers and the unconstrained register budget.
    if (params.b * params.h < 256) {
      constexpr size_t small_grid_smem_size =
          Sm80Fp8DecodeTraits::kSmemSize +
          2 * 256 * sizeof(cutlass::bfloat16_t);
      FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
          flash_decode_sm80_fp8_small_grid_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize, small_grid_smem_size));
      flash_decode_sm80_fp8_small_grid_kernel<<<dim3(1, params.b, params.h),
                                                Sm80Fp8DecodeTraits::kNThreads,
                                                small_grid_smem_size, stream>>>(
          params);
      FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    constexpr size_t decode_smem_size =
        Sm80Fp8CompactDecodeTraits::kSmemSize -
        Sm80Fp8CompactDecodeTraits::kBlockN *
            Sm80Fp8CompactDecodeTraits::kHeadDim +
        2 * 256 * sizeof(cutlass::bfloat16_t);
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        flash_decode_sm80_fp8_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, decode_smem_size));
    flash_decode_sm80_fp8_kernel<<<dim3(1, params.b, params.h),
                                   Sm80Fp8CompactDecodeTraits::kNThreads,
                                   decode_smem_size, stream>>>(params);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  constexpr size_t smem_size =
      Sm80Fp8Traits::kSmemSize + 2 * 256 * sizeof(cutlass::bfloat16_t);
  const dim3 grid(
      (params.seqlen_q + Sm80Fp8Traits::kBlockM - 1) / Sm80Fp8Traits::kBlockM,
      params.b, params.h);
  if (smem_size >= 48 * 1024) {
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        flash_fwd_sm80_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_size));
  }
  flash_fwd_sm80_fp8_kernel<<<grid, Sm80Fp8Traits::kNThreads, smem_size,
                              stream>>>(params);
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void flash_fwd_sm80_fp8_kernel_prequantized_q(
    const Flash_fwd_sm80_fp8_params params) {
  compute_attn_sm80_fp8<Sm80Fp8Traits, false, true, false, true>(params);
}

__global__ void flash_fwd_sm80_fp8_unaligned_kernel_prequantized_q(
    const Flash_fwd_sm80_fp8_params params) {
  compute_attn_sm80_fp8<Sm80Fp8Traits, false, false, false, true>(params);
}

__global__ __launch_bounds__(
    Sm80Fp8CompactDecodeTraits::kNThreads,
    3) void flash_decode_sm80_fp8_kernel_prequantized_q(const Flash_fwd_sm80_fp8_params
                                                            params) {
  compute_attn_sm80_fp8<Sm80Fp8CompactDecodeTraits, true, true, true, true>(
      params);
}

__global__ void flash_decode_sm80_fp8_small_grid_kernel_prequantized_q(
    const Flash_fwd_sm80_fp8_params params) {
  compute_attn_sm80_fp8<Sm80Fp8DecodeTraits, true, true, false, true>(params);
}

void run_mha_fwd_sm80_fp8_prequantized_q(Flash_fwd_sm80_fp8_params& params,
                                         cudaStream_t stream) {
  // Retain the original eight-byte loader for KV views that cannot use
  // sixteen-byte cp.async transfers. The backend's normal cache is aligned.
  const uint64_t kv_alignment = reinterpret_cast<uintptr_t>(params.k_ptr) |
                                reinterpret_cast<uintptr_t>(params.v_ptr) |
                                params.k_batch_stride | params.k_row_stride |
                                params.k_head_stride | params.v_batch_stride |
                                params.v_row_stride | params.v_head_stride;
  if ((kv_alignment & 15U) != 0) {
    constexpr size_t fallback_smem_size =
        Sm80Fp8Traits::kSmemSize + 2 * 256 * sizeof(cutlass::bfloat16_t);
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        flash_fwd_sm80_fp8_unaligned_kernel_prequantized_q,
        cudaFuncAttributeMaxDynamicSharedMemorySize, fallback_smem_size));
    const dim3 fallback_grid(
        (params.seqlen_q + Sm80Fp8Traits::kBlockM - 1) / Sm80Fp8Traits::kBlockM,
        params.b, params.h);
    flash_fwd_sm80_fp8_unaligned_kernel_prequantized_q<<<
        fallback_grid, Sm80Fp8Traits::kNThreads, fallback_smem_size, stream>>>(
        params);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (params.seqlen_q <= 16) {
    // For smaller grids, spills cost more than the extra CTA residency.
    // Retain separate raw K/V buffers and the unconstrained register budget.
    if (params.b * params.h < 256) {
      constexpr size_t small_grid_smem_size =
          Sm80Fp8DecodeTraits::kSmemSize +
          2 * 256 * sizeof(cutlass::bfloat16_t);
      FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
          flash_decode_sm80_fp8_small_grid_kernel_prequantized_q,
          cudaFuncAttributeMaxDynamicSharedMemorySize, small_grid_smem_size));
      flash_decode_sm80_fp8_small_grid_kernel_prequantized_q<<<
          dim3(1, params.b, params.h), Sm80Fp8DecodeTraits::kNThreads,
          small_grid_smem_size, stream>>>(params);
      FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    constexpr size_t decode_smem_size =
        Sm80Fp8CompactDecodeTraits::kSmemSize -
        Sm80Fp8CompactDecodeTraits::kBlockN *
            Sm80Fp8CompactDecodeTraits::kHeadDim +
        2 * 256 * sizeof(cutlass::bfloat16_t);
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        flash_decode_sm80_fp8_kernel_prequantized_q,
        cudaFuncAttributeMaxDynamicSharedMemorySize, decode_smem_size));
    flash_decode_sm80_fp8_kernel_prequantized_q<<<
        dim3(1, params.b, params.h), Sm80Fp8CompactDecodeTraits::kNThreads,
        decode_smem_size, stream>>>(params);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  constexpr size_t smem_size =
      Sm80Fp8Traits::kSmemSize + 2 * 256 * sizeof(cutlass::bfloat16_t);
  const dim3 grid(
      (params.seqlen_q + Sm80Fp8Traits::kBlockM - 1) / Sm80Fp8Traits::kBlockM,
      params.b, params.h);
  if (smem_size >= 48 * 1024) {
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        flash_fwd_sm80_fp8_kernel_prequantized_q,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  }
  flash_fwd_sm80_fp8_kernel_prequantized_q<<<grid, Sm80Fp8Traits::kNThreads,
                                             smem_size, stream>>>(params);
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
}

// Materialize each Q value and each referenced KV page once per prefill.
// FP8 QDQ arithmetic is shared with the existing kernel, including signed zero.
__global__ void stage_sm80_fp8_prefill_q(const Flash_fwd_sm80_fp8_params params,
                                         cutlass::bfloat16_t* staged_q) {
  if (params.compact_page_prefix != nullptr &&
      params.compact_page_prefix[params.b + 1] == 0)
    return;
  constexpr int kVec = 8;
  const int64_t vec = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t head_row = vec / (256 / kVec);
  if (head_row >= int64_t(params.total_q) * params.h) return;
  const int row = head_row / params.h;
  const int head = head_row % params.h;
  const int col = (vec % (256 / kVec)) * kVec;
  const auto* q = static_cast<const cutlass::bfloat16_t*>(params.q_ptr);
  const int64_t src = int64_t(row) * params.q_row_stride +
                      int64_t(head) * params.q_head_stride + col;
  using Vector = cutlass::Array<cutlass::bfloat16_t, kVec>;
  const auto values = *reinterpret_cast<const Vector*>(q + src);
  alignas(16) Vector converted;
  const float scale = __ldg(params.q_scale_ptr);
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    converted[i] =
        cutlass::bfloat16_t(scaled_e4m3fn_qdq(float(values[i]), scale));
  }
  *reinterpret_cast<uint4*>(staged_q + vec * kVec) =
      *reinterpret_cast<const uint4*>(&converted);
}

__global__ void stage_sm80_fp8_prefill_kv(
    const Flash_fwd_sm80_fp8_params params, cutlass::bfloat16_t* staged_k,
    cutlass::bfloat16_t* staged_v, int* staged_table, int pages) {
  const int page = blockIdx.x;
  const int batch = blockIdx.y;
  const int head = blockIdx.z;
  const int compact_page = batch * pages + page;
  if (head == 0 && threadIdx.x == 0) staged_table[compact_page] = compact_page;
  const int length = params.seqused_k[batch];
  if (page * 16 >= length) return;
  const int physical_page =
      params
          .block_table[int64_t(batch) * params.block_table_batch_stride + page];
  const auto* k = static_cast<const uint8_t*>(params.k_ptr);
  const auto* v = static_cast<const uint8_t*>(params.v_ptr);
  const float k_scale = __ldg(params.k_scale_ptr);
  const float v_scale = __ldg(params.v_scale_ptr);
  constexpr int kVec = 8;
  for (int vec = threadIdx.x; vec < 16 * 256 / kVec; vec += blockDim.x) {
    const int row = vec / (256 / kVec);
    const int col = (vec % (256 / kVec)) * kVec;
    if (page * 16 + row < length) {
      const int64_t k_offset = int64_t(physical_page) * params.k_batch_stride +
                               int64_t(row) * params.k_row_stride +
                               int64_t(head) * params.k_head_stride + col;
      const int64_t v_offset = int64_t(physical_page) * params.v_batch_stride +
                               int64_t(row) * params.v_row_stride +
                               int64_t(head) * params.v_head_stride + col;
      const int64_t out =
          ((int64_t(compact_page) * 16 + row) * params.h_k + head) * 256 + col;
      const uint64_t k_bits = *reinterpret_cast<const uint64_t*>(k + k_offset);
      const uint64_t v_bits = *reinterpret_cast<const uint64_t*>(v + v_offset);
      alignas(16) cutlass::Array<cutlass::bfloat16_t, kVec> k_values, v_values;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        k_values[i] = cutlass::bfloat16_t(
            decode_e4m3fn(static_cast<uint8_t>(k_bits >> (8 * i))) * k_scale);
        v_values[i] = cutlass::bfloat16_t(
            decode_e4m3fn(static_cast<uint8_t>(v_bits >> (8 * i))) * v_scale);
      }
      *reinterpret_cast<uint4*>(staged_k + out) =
          *reinterpret_cast<const uint4*>(&k_values);
      *reinterpret_cast<uint4*>(staged_v + out) =
          *reinterpret_cast<const uint4*>(&v_values);
    }
  }
}

using Sm80StagedPrefillTraits =
    Flash_fwd_kernel_traits<256, 64, 64, 4, false, false, cutlass::bfloat16_t>;

template <bool IsCausal>
__global__ __launch_bounds__(
    Sm80StagedPrefillTraits::
        kNThreads) void flash_fwd_sm80_staged_prefill_kernel(const Flash_fwd_params
                                                                 params) {
  compute_attn_splitkv<Sm80StagedPrefillTraits, IsCausal, false, false, false,
                       true, false, false, false>(params);
}

void run_mha_fwd_sm80_fp8_staged(const Flash_fwd_sm80_fp8_params& source,
                                 void* q, void* k, void* v, int* block_table,
                                 int pages_per_sequence, cudaStream_t stream,
                                 bool prequantized_q) {
  if (!prequantized_q) {
    const int64_t q_vectors = int64_t(source.total_q) * source.h * (256 / 8);
    stage_sm80_fp8_prefill_q<<<(q_vectors + 127) / 128, 128, 0, stream>>>(
        source, static_cast<cutlass::bfloat16_t*>(q));
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  }
  stage_sm80_fp8_prefill_kv<<<dim3(pages_per_sequence, source.b, source.h_k),
                              128, 0, stream>>>(
      source, static_cast<cutlass::bfloat16_t*>(k),
      static_cast<cutlass::bfloat16_t*>(v), block_table, pages_per_sequence);
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  Flash_fwd_params params = source;
  params.q_ptr = prequantized_q ? source.q_ptr : q;
  params.k_ptr = k;
  params.v_ptr = v;
  params.q_row_stride = prequantized_q ? source.q_row_stride : params.h * 256;
  params.q_head_stride = prequantized_q ? source.q_head_stride : 256;
  params.k_batch_stride = params.v_batch_stride = 16 * params.h_k * 256;
  params.k_row_stride = params.v_row_stride = params.h_k * 256;
  params.k_head_stride = params.v_head_stride = 256;
  params.block_table = block_table;
  params.block_table_batch_stride = pages_per_sequence;
  params.num_splits = 1;
  constexpr size_t smem_size = Sm80StagedPrefillTraits::kSmemSize;
  const dim3 grid((params.seqlen_q + 63) / 64, params.b, params.h);
  BOOL_SWITCH(params.is_causal, IsCausal, [&] {
    auto kernel = &flash_fwd_sm80_staged_prefill_kernel<IsCausal>;
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    kernel<<<grid, Sm80StagedPrefillTraits::kNThreads, smem_size, stream>>>(
        params);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

__global__ void compact_sm80_page_descriptor(
    const Flash_fwd_sm80_fp8_params params, int64_t* prefix, int64_t capacity) {
  __shared__ int64_t counts[kSm80CompactMaxBatch];
  const int tid = threadIdx.x;
  int64_t pages = 0;
  if (tid < params.b) {
    const int qlen = params.cu_seqlens_q[tid + 1] - params.cu_seqlens_q[tid];
    if (qlen >= kSm80CompactMinQuery) {
      pages = (int64_t(params.seqused_k[tid]) + 15) / 16;
    }
  }
  counts[tid] = pages;
  __syncthreads();
  for (int offset = 1; offset < kSm80CompactMaxBatch; offset *= 2) {
    const int64_t prior = tid >= offset ? counts[tid - offset] : 0;
    __syncthreads();
    counts[tid] += prior;
    __syncthreads();
  }
  if (tid < params.b) prefix[tid + 1] = counts[tid];
  if (tid == 0) {
    prefix[0] = 0;
    const int64_t total = counts[kSm80CompactMaxBatch - 1];
    prefix[params.b + 1] = total > 0 && total <= capacity ? 1 : 0;
  }
}

__global__ void stage_sm80_fp8_compact_kv(
    const Flash_fwd_sm80_fp8_params params, cutlass::bfloat16_t* staged_k,
    cutlass::bfloat16_t* staged_v, int* staged_table, int pages_per_sequence) {
  const auto* prefix = params.compact_page_prefix;
  if (prefix[params.b + 1] == 0) return;
  const int64_t total = prefix[params.b] * params.h_k;
  const auto* k = static_cast<const uint8_t*>(params.k_ptr);
  const auto* v = static_cast<const uint8_t*>(params.v_ptr);
  const float k_scale = __ldg(params.k_scale_ptr);
  const float v_scale = __ldg(params.v_scale_ptr);
  constexpr int kVec = 8;
  // A bounded grid visits actual pages, including interleaved long sequences.
  for (int64_t item = blockIdx.x; item < total; item += gridDim.x) {
    const int64_t compact_page = item / params.h_k;
    const int head = item % params.h_k;
    int lo = 0, hi = params.b;
    while (lo < hi) {
      const int middle = (lo + hi) / 2;
      if (prefix[middle + 1] <= compact_page)
        lo = middle + 1;
      else
        hi = middle;
    }
    const int batch = lo;
    const int page = int(compact_page - prefix[batch]);
    if (head == 0 && threadIdx.x == 0) {
      staged_table[int64_t(batch) * pages_per_sequence + page] =
          int(compact_page);
    }
    const int length = params.seqused_k[batch];
    const int physical_page =
        params.block_table[int64_t(batch) * params.block_table_batch_stride +
                           page];
    for (int vec = threadIdx.x; vec < 16 * 256 / kVec; vec += blockDim.x) {
      const int row = vec / (256 / kVec);
      const int col = (vec % (256 / kVec)) * kVec;
      if (page * 16 + row >= length) continue;
      const int64_t k_offset = int64_t(physical_page) * params.k_batch_stride +
                               int64_t(row) * params.k_row_stride +
                               int64_t(head) * params.k_head_stride + col;
      const int64_t v_offset = int64_t(physical_page) * params.v_batch_stride +
                               int64_t(row) * params.v_row_stride +
                               int64_t(head) * params.v_head_stride + col;
      const int64_t target =
          ((compact_page * 16 + row) * params.h_k + head) * 256 + col;
      const uint64_t k_bits = *reinterpret_cast<const uint64_t*>(k + k_offset);
      const uint64_t v_bits = *reinterpret_cast<const uint64_t*>(v + v_offset);
      alignas(16) cutlass::Array<cutlass::bfloat16_t, kVec> k_values, v_values;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        k_values[i] = cutlass::bfloat16_t(
            decode_e4m3fn(static_cast<uint8_t>(k_bits >> (8 * i))) * k_scale);
        v_values[i] = cutlass::bfloat16_t(
            decode_e4m3fn(static_cast<uint8_t>(v_bits >> (8 * i))) * v_scale);
      }
      *reinterpret_cast<uint4*>(staged_k + target) =
          *reinterpret_cast<const uint4*>(&k_values);
      *reinterpret_cast<uint4*>(staged_v + target) =
          *reinterpret_cast<const uint4*>(&v_values);
    }
  }
}

template <bool IsCausal>
__global__ __launch_bounds__(
    Sm80StagedPrefillTraits::
        kNThreads) void flash_fwd_sm80_compact_prefill_kernel(const Flash_fwd_sm80_fp8_params
                                                                  params) {
  const int batch = blockIdx.y;
  const int qlen = params.cu_seqlens_q[batch + 1] - params.cu_seqlens_q[batch];
  if (qlen < kSm80CompactMinQuery ||
      params.compact_page_prefix[params.b + 1] == 0)
    return;
  compute_attn_splitkv<Sm80StagedPrefillTraits, IsCausal, false, false, false,
                       true, false, false, false>(params);
}

void run_mha_fwd_sm80_fp8_compact(Flash_fwd_sm80_fp8_params& source,
                                  void* workspace,
                                  const Sm80CompactLayout& layout,
                                  int pages_per_sequence, int gather_blocks,
                                  cudaStream_t stream) {
  auto* base = static_cast<char*>(workspace);
  auto* table = reinterpret_cast<int*>(base + layout.table_offset);
  auto* prefix = reinterpret_cast<int64_t*>(base + layout.descriptor_offset);
  auto* q = reinterpret_cast<cutlass::bfloat16_t*>(base);
  auto* k = reinterpret_cast<cutlass::bfloat16_t*>(base + layout.k_offset);
  auto* v = reinterpret_cast<cutlass::bfloat16_t*>(base + layout.v_offset);
  source.compact_page_prefix = prefix;
  compact_sm80_page_descriptor<<<1, kSm80CompactMaxBatch, 0, stream>>>(
      source, prefix, layout.page_capacity);
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  const int64_t q_vectors = int64_t(source.total_q) * source.h * (256 / 8);
  stage_sm80_fp8_prefill_q<<<(q_vectors + 127) / 128, 128, 0, stream>>>(source,
                                                                        q);
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  stage_sm80_fp8_compact_kv<<<gather_blocks, 128, 0, stream>>>(
      source, k, v, table, pages_per_sequence);
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  auto staged = source;
  staged.q_ptr = q;
  staged.k_ptr = k;
  staged.v_ptr = v;
  staged.q_row_stride = staged.h * 256;
  staged.q_head_stride = 256;
  staged.k_batch_stride = staged.v_batch_stride = 16 * staged.h_k * 256;
  staged.k_row_stride = staged.v_row_stride = staged.h_k * 256;
  staged.k_head_stride = staged.v_head_stride = 256;
  staged.block_table = table;
  staged.block_table_batch_stride = pages_per_sequence;
  staged.num_splits = 1;
  constexpr size_t bytes = Sm80StagedPrefillTraits::kSmemSize;
  BOOL_SWITCH(staged.is_causal, IsCausal, [&] {
    auto kernel = &flash_fwd_sm80_compact_prefill_kernel<IsCausal>;
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<dim3((staged.seqlen_q + 63) / 64, staged.b, staged.h),
             Sm80StagedPrefillTraits::kNThreads, bytes, stream>>>(staged);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  });
  // This launch writes 9..511 queries or all long queries on slab overflow.
  run_mha_fwd_sm80_fp8(source, stream);
}

}  // namespace FLASH_NAMESPACE

namespace FLASH_NAMESPACE {
template <bool UseAsync>
__global__ void group32_fp8_split(const Flash_fwd_sm80_fp8_params params) {
  compute_attn_sm80_fp8<Sm80Fp8DecodeTraits, true, UseAsync, false, false,
                        true>(params);
}
template <int LogSplits>
__global__ void group32_combine(const Flash_fwd_sm80_fp8_params params) {
  if (params.max_query_len) {
    // This private mixed path always uses Q=16, H=4 after GQA packing.
    // Each combiner CTA covers four contiguous [batch, head, row] entries;
    // H*Q is divisible by four, so a CTA never spans two sequences.
    const int batch = (int64_t(blockIdx.x) * 4) / (params.h * params.seqlen_q);
    const int length =
        params.cu_seqlens_q[batch + 1] - params.cu_seqlens_q[batch];
    if (length > params.max_query_len) return;
  }
  auto combine = params;
  if (!params.packed_decode_gqa) {
    combine.o_ptr = params.split_padded_out;
    combine.softmax_lse_ptr = params.split_padded_lse;
    combine.o_batch_stride = params.h * params.seqlen_q * 256;
    combine.o_head_stride = params.seqlen_q * 256;
    combine.o_row_stride = 256;
    combine.unpadded_lse = false;
  }
  combine_attn_seqk_parallel<Sm80Fp8DecodeTraits, 4, LogSplits, true>(combine);
}

__global__ void group32_unpad_split(const Flash_fwd_sm80_fp8_params params) {
  constexpr int kVec = 8;
  const int batch = blockIdx.x;
  const int begin = params.cu_seqlens_q[batch];
  const int length = params.cu_seqlens_q[batch + 1] - begin;
  if (params.max_query_len && length > params.max_query_len) return;
  const auto* padded =
      static_cast<const cutlass::bfloat16_t*>(params.split_padded_out);
  auto* output = static_cast<cutlass::bfloat16_t*>(params.o_ptr);
  for (int i = threadIdx.x; i < length * params.h * (256 / kVec);
       i += blockDim.x) {
    const int col = (i % (256 / kVec)) * kVec;
    const int head = (i / (256 / kVec)) % params.h;
    const int row = i / ((256 / kVec) * params.h);
    const int64_t source =
        ((int64_t(batch) * params.h + head) * params.seqlen_q + row) * 256;
    const int64_t target = int64_t(begin + row) * params.o_row_stride +
                           int64_t(head) * params.o_head_stride;
    *reinterpret_cast<uint4*>(output + target + col) =
        *reinterpret_cast<const uint4*>(padded + source + col);
    if (col == 0 && params.return_softmax_lse) {
      static_cast<float*>(
          params
              .softmax_lse_ptr)[int64_t(head) * params.total_q + begin + row] =
          static_cast<const float*>(params.split_padded_lse)[source / 256];
    }
  }
}
void run_mha_fwd_sm80_fp8_split(Flash_fwd_sm80_fp8_params& params,
                                cudaStream_t stream) {
  constexpr size_t bytes =
      Sm80Fp8DecodeTraits::kSmemSize + 2 * 256 * sizeof(cutlass::bfloat16_t);
  const uint64_t alignment = reinterpret_cast<uintptr_t>(params.k_ptr) |
                             reinterpret_cast<uintptr_t>(params.v_ptr) |
                             params.k_batch_stride | params.k_row_stride |
                             params.k_head_stride | params.v_batch_stride |
                             params.v_row_stride | params.v_head_stride;
  BOOL_SWITCH((alignment & 15U) == 0, UseAsync, [&] {
    auto kernel = &group32_fp8_split<UseAsync>;
    FLASHATTENTION_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<dim3(params.num_splits, params.b, params.h), 128, bytes, stream>>>(
        params);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  });
  const dim3 grid((params.b * params.h * params.seqlen_q + 3) / 4);
  if (params.num_splits <= 2)
    group32_combine<1><<<grid, 128, 0, stream>>>(params);
  else if (params.num_splits <= 4)
    group32_combine<2><<<grid, 128, 0, stream>>>(params);
  else if (params.num_splits <= 8)
    group32_combine<3><<<grid, 128, 0, stream>>>(params);
  else if (params.num_splits <= 16)
    group32_combine<4><<<grid, 128, 0, stream>>>(params);
  else if (params.num_splits <= 32)
    group32_combine<5><<<grid, 128, 0, stream>>>(params);
  else if (params.num_splits <= 64)
    group32_combine<6><<<grid, 128, 0, stream>>>(params);
  else if (params.num_splits <= 128)
    group32_combine<7><<<grid, 128, 0, stream>>>(params);
  FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  if (!params.packed_decode_gqa) {
    group32_unpad_split<<<params.b, 128, 0, stream>>>(params);
    FLASHATTENTION_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
}  // namespace FLASH_NAMESPACE
