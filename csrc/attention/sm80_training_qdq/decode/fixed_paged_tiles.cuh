// Input adapters for the original training kernel. Mat is its own shared-memory
// layout.
#pragma once
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "common.cuh"
#include <cuda_fp16.h>
#include "fixed_training_dispatch.cuh"

struct FixedPagedParams : QdqCudaParams {
  const int* lengths;
  const int* table;
  int page_size;
  int sm_count, scratch_width;
  int64_t table_stride, q_row, q_head, kv_page, kv_row;
};

namespace fixed_paged {
using namespace qdq_cuda;

template <int Rows, bool Query, bool ValueLayout = false>
__device__ __forceinline__ void stage(BF* dst, const FixedPagedParams& p,
                                      const void* data, int b, int h, int first,
                                      int length) {
  int lane = threadIdx.x % 32;

  for (int physical_row = threadIdx.x / 32; physical_row < Rows;
       physical_row += 4) {
    const int r =
        ValueLayout ? (physical_row / 16) * 16 + (lane % 16) : physical_row;
    const int col =
        ValueLayout ? ((physical_row % 16) * 2 + (lane / 16)) * 8 : lane * 8;
    alignas(16) BF values[8]{};
    int pos = first + r;
    if (pos < length) {
      if constexpr (Query) {
        const auto* src = static_cast<const BF*>(data) +
                          (int64_t(p.cq[b]) + pos) * p.q_row + h * p.q_head +
                          col;
        *reinterpret_cast<uint4*>(values) =
            *reinterpret_cast<const uint4*>(src);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          values[j] = BF(quant_qkv(__fdiv_rn(float(values[j]), *p.qs)));
      } else {
        int physical = p.table[int64_t(b) * p.table_stride + pos / p.page_size];
        const auto* src =
            static_cast<const uint8_t*>(data) + int64_t(physical) * p.kv_page +
            (ValueLayout ? (int64_t(col / 16) * p.kv_row +
                            ((col / 8) % 2) * 128 + (pos % 16) * 8 + col % 8)
                         : int64_t(pos % p.page_size) * p.kv_row + col);
        uint64_t bytes = *reinterpret_cast<const uint64_t*>(src);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint8_t byte = uint8_t(bytes >> (8 * j));
          auto half =
              __ushort_as_half(((byte & 127) << 7) | ((byte & 128) << 8));
          values[j] = BF((byte & 127) == 127 ? __int_as_float(0x7fc00000)
                                             : __half2float(half) * 256.f);
        }
      }
    }
    auto offset = Mat<Rows, 256>{}(r, col);
    *reinterpret_cast<uint4*>(dst + offset) = *reinterpret_cast<uint4*>(values);
  }
  __syncthreads();
}
}  // namespace fixed_paged
