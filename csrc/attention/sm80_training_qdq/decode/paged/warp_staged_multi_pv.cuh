// Two warps expand the paged V sectors, a third copies the already rounded
// probability rows, and warp 0 consumes the previous group in training order.
__device__ __forceinline__ void prepare_multi_pv_group(
    const Qdq256Params& p, const uint8_t* sector, const int* table,
    const float* scores, int query_count, int last_tile, int length,
    const unsigned* exact, uint4* values, uint16_t* probabilities) {
  constexpr int slots = 4 * 128;
  const int first_token = max(0, last_tile - 3) * 128;
  const int count = (last_tile + 1) * 128 - first_token;
  const int tid = threadIdx.x;
  if (tid >= 96) {
    const int lane = tid - 96;
    for (int row = 0; row < query_count; ++row) {
      const float* score_row = scores + int64_t(row) * p.h * p.score_stride;
      const uint16_t* rounded =
          probability_tail(score_row, length) + first_token;
      for (int slot = lane * 8; slot < count; slot += 32 * 8) {
        pv_copy_async<16>(probabilities + row * slots + slot, rounded + slot,
                          true);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  } else {
    const int worker = tid - 32;
    constexpr int loads = slots / 64;
    int pages[loads];
    uint64_t raw[loads];
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int slot = worker + i * 64;
      const int token = first_token + slot;
      pages[i] = slot < count && token < length ? table[token / 16] : -1;
    }
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int token = first_token + worker + i * 64;
      raw[i] = pages[i] < 0
                   ? 0
                   : *reinterpret_cast<const uint64_t*>(
                         sector + int64_t(pages[i]) * p.v_batch_stride +
                         (token % 16) * 8);
    }
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int slot = worker + i * 64;
      if (slot < count) values[slot] = decode_eight_values(raw[i], exact);
    }
  }
}

__device__ __forceinline__ void warp_staged_multi_pv(const Qdq256Params p,
                                                     int first, int query_count,
                                                     int length) {
  constexpr int slots = 4 * 128;
  __shared__ uint4 values[2][slots];
  __shared__ __align__(16) uint16_t probabilities[2][4][slots];
  __shared__ unsigned exact[256];
  const int tid = threadIdx.x;
  const int head = blockIdx.y;
  const int col = 8 * (blockIdx.x - p.seqlen_q);
  const int query = (tid % 32) / 4;
  const int pair = 2 * (tid % 4);
  const int cap = (p.score_stride + 127) / 128;
  const int64_t first_row = int64_t(first) * p.h + head;
  const float* scores = p.scores + first_row * p.score_stride;
  float* factor =
      query < query_count
          ? p.factors + (first_row + int64_t(query) * p.h) * p.factor_stride
          : nullptr;
  const int* table =
      p.block_table + int64_t(blockIdx.z) * p.block_table_batch_stride;
  const uint8_t* sector = static_cast<const uint8_t*>(p.v_ptr) +
                          (col / 16) * p.v_row_stride + (col % 16) * 16 +
                          (head / p.h_h_k_ratio) * p.v_head_stride;
  for (int i = tid; i < 256; i += 128) exact[i] = code_to_bf16(uint8_t(i));
  __syncthreads();

  int active = 0;
  const int last_tile = (length - 1) / 128;
  if (tid >= 32)
    prepare_multi_pv_group(p, sector, table, scores, query_count, last_tile,
                           length, exact, values[0], &probabilities[0][0][0]);
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int last = last_tile; last >= 0; last -= 4) {
    if (tid >= 96) asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (tid >= 32) {
      if (last >= 4)
        prepare_multi_pv_group(p, sector, table, scores, query_count, last - 4,
                               length, exact, values[active ^ 1],
                               &probabilities[active ^ 1][0][0]);
    } else {
      const int lo = max(0, last - 3);
      for (int tile = last; tile >= lo; --tile) {
        const float carry = factor ? factor[cap + tile] : 0.f;
        d0 = __fmul_rn(d0, carry);
        d1 = __fmul_rn(d1, carry);
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
          const int offset = (tile - lo) * 128 + k;
          const uint2 b = load_value_fragment(values[active] + offset, tid);
          unsigned a0 = 0, a2 = 0;
          if (query < query_count) {
            const auto* a = probabilities[active][query] + offset + pair;
            a0 = *reinterpret_cast<const unsigned*>(a);
            a2 = *reinterpret_cast<const unsigned*>(a + 8);
          }
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%5}, {%7,%8}, {%0,%1,%2,%3};"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0), "r"(0), "r"(a2), "r"(b.x), "r"(b.y));
        }
      }
    }
    active ^= 1;
  }
  if (tid < 32 && factor) {
    factor[col + pair] = d0;
    factor[col + pair + 1] = d1;
  }
}
