// Paged SM80 input adapters for the D256 forward kernel.
#pragma once
#include <cuda_fp16.h>

namespace FLASH_NAMESPACE {
template <bool ValueLayout = false, typename Params, typename Storage>
__device__ __forceinline__ void stage_paged_tile(
    const Params& p, Storage& target, const uint8_t* input, int batch, int head,
    int tile, int length, int64_t page_stride, int64_t row_stride,
    int64_t head_stride) {
  // One warp reads a 256-byte cache row, using the same 8-byte vector per
  // lane as the vLLM GQA paged load. K/V may be views of one interleaved cache.
  const int lane = threadIdx.x % 32;

  const int* table =
      p.block_table + int64_t(batch) * p.block_table_batch_stride;
  for (int physical_row = threadIdx.x / 32; physical_row < 128;
       physical_row += blockDim.x / 32) {
    const int r =
        ValueLayout ? (physical_row / 16) * 16 + (lane % 16) : physical_row;
    const int col =
        ValueLayout ? ((physical_row % 16) * 2 + (lane / 16)) * 8 : lane * 8;
    const int n = tile * 128 + r;
    uint64_t bytes = 0;
    if (n < length) {
      const int pg = table[n / 16];
      const int64_t offset =
          int64_t(pg) * page_stride +
          (ValueLayout ? (int64_t(col / 16) * row_stride +
                          ((col / 8) % 2) * 128 + (n % 16) * 8 + col % 8)
                       : (n % 16) * row_stride + col) +
          int64_t(head) * head_stride;
      bytes = *reinterpret_cast<const uint64_t*>(input + offset);
    }
    alignas(16) cutlass::bfloat16_t values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint8_t b = uint8_t(bytes >> (j * 8));
      const auto fp16 = __ushort_as_half(((b & 127) << 7) | ((b & 128) << 8));
      values[j] =
          cutlass::bfloat16_t((b & 127) == 127 ? __int_as_float(0x7fc00000)
                                               : __half2float(fp16) * 256.f);
    }
    const auto dest = target.layout()(cute::make_coord(r, col));
    *reinterpret_cast<uint4*>(target.data().get() + dest) =
        *reinterpret_cast<uint4*>(values);
  }
}

template <typename Params, typename Storage, typename Info>
__device__ __forceinline__ void stage_query_codes(const Params& p, Storage& dst,
                                                  const Info& info, int seq,
                                                  int head, int mblock) {
  const auto* base = static_cast<const cutlass::bfloat16_t*>(p.q_ptr) +
                     info.q_offset(p.q_batch_stride, p.q_row_stride, seq) +
                     int64_t(head) * p.q_head_stride;
  for (int idx = threadIdx.x; idx < 64 * 32; idx += blockDim.x) {
    const int r = idx / 32, col = (idx % 32) * 8;
    const int pos = mblock * 64 + r;
    alignas(16) cutlass::bfloat16_t values[8]{};
    if (pos < info.actual_seqlen_q) {
      *reinterpret_cast<uint4*>(values) = *reinterpret_cast<const uint4*>(
          base + int64_t(pos) * p.q_row_stride + col);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float x = __fdiv_rn(float(values[j]), *p.q_scale);
        float a = fminf(fabsf(x), 448.f);
        unsigned bits = __float_as_uint(a);
        float n = __uint_as_float((bits + 0x7ffffu + ((bits >> 20) & 1u)) &
                                  0xfff00000u);
        float rounded = a < 0.015625f ? nearbyintf(a * 512.f) / 512.f : n;
        values[j] = cutlass::bfloat16_t(isnan(x) ? x : copysignf(rounded, x));
      }
    }
    auto dest = dst.layout()(cute::make_coord(r, col));
    *reinterpret_cast<uint4*>(dst.data().get() + dest) =
        *reinterpret_cast<uint4*>(values);
  }
}
}  // namespace FLASH_NAMESPACE
