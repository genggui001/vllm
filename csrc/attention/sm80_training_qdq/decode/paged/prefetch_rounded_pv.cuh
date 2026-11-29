// Copy one group of four descending tiles into the inactive buffer. The rounded
// probability entries were produced by tile_probabilities inside existing score
// slack.
__device__ __forceinline__ void prefetch_rounded_pv(
    const Qdq256Params p, int b, int head, int first, int count, int len,
    int col, int last, uint64_t* value_dst, uint16_t* prob_dst) {
  constexpr int tiles = 4, span = tiles * 128;
  const int tid = threadIdx.x, lo = max(0, last - tiles + 1);
  const auto* base = static_cast<const uint8_t*>(p.v_ptr);
  const int64_t table = int64_t(b) * p.block_table_batch_stride;
  int page[tiles];
#pragma unroll
  for (int t = 0; t < tiles; ++t) {
    const int token = (lo + t) * 128 + tid;
    page[t] = (lo + t <= last && token < len)
                  ? p.block_table[table + token / 16]
                  : -1;
  }
#pragma unroll
  for (int t = 0; t < tiles; ++t)
    if (lo + t <= last) {
      const int pid = page[t];
      const uint8_t* vsrc = base;
      if (pid >= 0)
        vsrc += int64_t(pid) * p.v_batch_stride + (col / 16) * p.v_row_stride +
                (head / p.h_h_k_ratio) * p.v_head_stride + (col % 16) * 16 +
                (tid % 16) * 8;
      pv_copy_async<8>(value_dst + t * 128 + tid, vsrc, pid >= 0);
      const int r = tid / 16, offset = (tid % 16) * 8;
      if (r < count) {
        const float* row =
            p.scores + (int64_t(first + r) * p.h + head) * p.score_stride;
        const uint16_t* psrc =
            probability_tail(row, len) + (lo + t) * 128 + offset;
        pv_copy_async<16>(prob_dst + r * span + t * 128 + offset, psrc, true);
      }
    }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void rounded_pv_product(const Qdq256Params p,
                                                   int first, int count,
                                                   int len) {
  constexpr int span = 4 * 128;
  __shared__ __align__(16) uint64_t raw[2][span];
  __shared__ __align__(16) uint16_t probs[2][4][span];
  __shared__ uint4 values[span];
  __shared__ unsigned exact[256];
  const int tid = threadIdx.x, lane = tid % 32, m = lane / 4,
            pair = 2 * (lane % 4);
  const int b = blockIdx.z, head = blockIdx.y,
            col = 8 * (blockIdx.x - p.seqlen_q),
            cap = (p.score_stride + 127) / 128;
  for (int i = tid; i < 256; i += 128) exact[i] = code_to_bf16(uint8_t(i));
  const int64_t id = int64_t(first + m) * p.h + head;
  const float* factor = m < count ? p.factors + id * p.factor_stride : nullptr;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  int active = 0;
  prefetch_rounded_pv(p, b, head, first, count, len, col, (len - 1) / 128,
                      raw[0], &probs[0][0][0]);
  for (int last = (len - 1) / 128; last >= 0; last -= 4) {
    const int lo = max(0, last - 3);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (last >= 4)
      prefetch_rounded_pv(p, b, head, first, count, len, col, last - 4,
                          raw[active ^ 1], &probs[active ^ 1][0][0]);
#pragma unroll
    for (int t = 0; t < 4; ++t)
      if (lo + t <= last)
        values[t * 128 + tid] =
            decode_eight_values(raw[active][t * 128 + tid], exact);
    __syncthreads();
    if (tid < 32)
      for (int tile = last; tile >= lo; --tile) {
        const float carry = factor ? factor[cap + tile] : 0.f;
        d0 = __fmul_rn(d0, carry);
        d1 = __fmul_rn(d1, carry);
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
          const int offset = (tile - lo) * 128 + k;
          const uint2 v = load_value_fragment(values + offset, lane);
          unsigned a0 = 0, a2 = 0;
          if (m < count) {
            const auto* pr = probs[active][m] + offset + pair;
            a0 = unsigned(pr[0]) | (unsigned(pr[1]) << 16);
            a2 = unsigned(pr[8]) | (unsigned(pr[9]) << 16);
          }
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%5}, {%7,%8}, {%0,%1,%2,%3};"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0), "r"(0), "r"(a2), "r"(v.x), "r"(v.y));
        }
      }
    active ^= 1;
  }
  if (tid < 32 && m < count) {
    float* dst = p.factors + id * p.factor_stride + col + pair;
    dst[0] = d0;
    dst[1] = d1;
  }
}
