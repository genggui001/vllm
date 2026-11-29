#include "native_denominator_tile_transfer.cuh"
__device__ __forceinline__ void async_overlap_denominator(
    const Qdq256Params p) {
  const int b = blockIdx.z, head = blockIdx.y, row = blockIdx.x,
            start = p.cu_seqlens_q[b], qn = p.cu_seqlens_q[b + 1] - start;
  if (row >= qn) return;
  const int len = p.seqused_k[b], tid = threadIdx.x;
  if (len > p.score_stride) return;
  if (!len) {
    auto* o = static_cast<cutlass::bfloat16_t*>(p.o_ptr) +
              int64_t(start + row) * p.o_row_stride + head * p.o_head_stride;
    for (int c = tid; c < 256; c += 32) o[c] = cutlass::bfloat16_t(0);
    if (!tid)
      static_cast<float*>(
          p.softmax_lse_ptr)[int64_t(head) * p.total_q + start + row] =
          -INFINITY;
    return;
  }
  const int cap = (p.score_stride + 127) / 128, lane = tid & 3;
  float* f = p.factors + (int64_t(start + row) * p.h + head) * p.factor_stride;
  const float* score =
      p.scores + (int64_t(start + row) * p.h + head) * p.score_stride;
  if (!checkpoint_uses_native(len, p.sm_count)) {
    generic_short_denominator<true>(p, f, score, len,
                                    head * p.total_q + start + row);
    return;
  }
  const float den = native_tile_transfer_sum(score, f + cap, len);
  if (!tid) {
    const float peak = f[p.factor_stride - 1];
    float inv = 0.f;
    if (den > 0) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(den));
    f[p.factor_stride - 1] = __fmul_rn(inv, *p.v_scale);
    static_cast<float*>(
        p.softmax_lse_ptr)[int64_t(head) * p.total_q + start + row] =
        den > 0 ? __fsub_rn(__fadd_rn(peak, __log2f(den)), 8.f) : -INFINITY;
  }
}

// All lanes issue independent reads for the next group of pages while the
// current group is converted to BF16 and consumed in training MMA order.
template <int Bytes>
__device__ __forceinline__ void pv_copy_async(void* shared, const void* src,
                                              bool valid) {
  const unsigned address =
      static_cast<unsigned>(__cvta_generic_to_shared(shared));
  const int live_bytes = valid ? Bytes : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(address),
               "l"(src), "n"(Bytes), "r"(live_bytes)
               : "memory");
}

template <int Queries, int Tiles, bool StageP>
__device__ __forceinline__ void prefetch_pv_pages(const Qdq256Params p,
                                                  int batch, int head,
                                                  int first, int qn, int len,
                                                  int col, int last,
                                                  uint64_t* vbuf, float* pbuf) {
  const int tid = threadIdx.x, lo = max(0, last - Tiles + 1),
            count = last - lo + 1;
  const auto* base = static_cast<const uint8_t*>(p.v_ptr);
  int pages[Tiles];
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
    const int token = 128 * (lo + t) + tid;
    pages[t] = t < count && token < len
                   ? p.block_table[int64_t(batch) * p.block_table_batch_stride +
                                   token / 16]
                   : -1;
  }
#pragma unroll
  for (int t = 0; t < Tiles; ++t)
    if (t < count) {
      const int page = pages[t], token = 128 * (lo + t) + tid;
      const uint8_t* v = base;
      if (page >= 0)
        v += int64_t(page) * p.v_batch_stride + (col / 16) * p.v_row_stride +
             (head / p.h_h_k_ratio) * p.v_head_stride + (col % 16) * 16 +
             (tid % 16) * 8;
      pv_copy_async<8>(vbuf + 128 * t + tid, v, page >= 0);
      if constexpr (StageP) {
        for (int r = 0; r < qn; ++r) {
          const float* prob =
              p.scores + (int64_t(first + r) * p.h + head) * p.score_stride;
          pv_copy_async<4>(pbuf + (r * Tiles + t) * 128 + tid,
                           token < len ? prob + token : prob, token < len);
        }
      }
    }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

#include "prefetch_rounded_pv.cuh"
#include "warp_staged_multi_pv.cuh"
template <int Queries, bool StageP>
__global__ void async_denominator_and_pv(const Qdq256Params p) {
  if (blockIdx.x < p.seqlen_q) {
    if (threadIdx.x < 32) async_overlap_denominator(p);
    return;
  }
  const int b = blockIdx.z, head = blockIdx.y, first = p.cu_seqlens_q[b];
  const int qn = p.cu_seqlens_q[b + 1] - first, len = p.seqused_k[b];
  if (!qn || !len || len > p.score_stride) return;
  if (Queries == 4 && !StageP && can_prefetch_rounded_probabilities(p, len)) {
    warp_staged_multi_pv(p, first, qn, len);
    return;
  }
  constexpr int tiles = 4, rows = tiles * 128;
  __shared__ uint64_t raw_v[2][rows];
  __shared__ float raw_p[2][StageP ? Queries * rows : 1];
  __shared__ uint4 values[rows];
  __shared__ uint16_t probabilities[Queries][rows];
  __shared__ unsigned exact[256];
  const int tid = threadIdx.x, lane = tid % 32, m = lane / 4,
            pair = 2 * (lane % 4);
  const int col = 8 * (blockIdx.x - p.seqlen_q),
            cap = (p.score_stride + 127) / 128;
  for (int code = tid; code < 256; code += 128)
    exact[code] = code_to_bf16(uint8_t(code));
  const int64_t id = int64_t(first + m) * p.h + head;
  const float* factor = m < qn ? p.factors + id * p.factor_stride : nullptr;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  int active = 0;
  prefetch_pv_pages<Queries, tiles, StageP>(
      p, b, head, first, qn, len, col, (len - 1) / 128, raw_v[0], raw_p[0]);
  for (int last = (len - 1) / 128; last >= 0; last -= tiles) {
    const int lo = max(0, last - tiles + 1), count = last - lo + 1;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (last >= tiles)
      prefetch_pv_pages<Queries, tiles, StageP>(p, b, head, first, qn, len, col,
                                                last - tiles, raw_v[active ^ 1],
                                                raw_p[active ^ 1]);
#pragma unroll
    for (int t = 0; t < tiles; ++t)
      if (t < count) {
        values[t * 128 + tid] =
            decode_eight_values(raw_v[active][t * 128 + tid], exact);
        for (int r = 0; r < qn; ++r) {
          float prob;
          if constexpr (StageP) {
            prob = raw_p[active][(r * tiles + t) * 128 + tid];
          } else {
            const int token = (lo + t) * 128 + tid;
            const float* s =
                p.scores + (int64_t(first + r) * p.h + head) * p.score_stride;
            prob = token < len ? s[token] : 0.f;
          }
          probabilities[r][t * 128 + tid] =
              uint16_t(quantized_probability_bits(prob) >> 16);
        }
      }
    __syncthreads();
    if (tid < 32)
      for (int t = last; t >= lo; --t) {
        float carry = factor ? factor[cap + t] : 0.f;
        d0 = __fmul_rn(d0, carry);
        d1 = __fmul_rn(d1, carry);
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
          int offset = (t - lo) * 128 + k;
          uint2 bfrag = load_value_fragment(values + offset, lane);
          unsigned a0 = 0, a2 = 0;
          if (m < qn) {
            const auto* prob = probabilities[m] + offset + pair;
            a0 = unsigned(prob[0]) | (unsigned(prob[1]) << 16);
            a2 = unsigned(prob[8]) | (unsigned(prob[9]) << 16);
          }
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%5}, {%7,%8}, {%0,%1,%2,%3};"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0), "r"(0), "r"(a2), "r"(bfrag.x), "r"(bfrag.y));
        }
      }
    active ^= 1;
  }
  if (tid < 32 && m < qn) {
    float* dst = p.factors + id * p.factor_stride + col + pair;
    dst[0] = d0;
    dst[1] = d1;
  }
}
