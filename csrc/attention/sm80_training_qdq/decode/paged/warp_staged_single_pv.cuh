// A warp computes one 8-column output stripe for one or two consecutive GQA
// heads. Two heads occupy separate MMA rows and share the same V fragment.
// Each head keeps its own probabilities, accumulator rescaling, and output.
template <int Heads>
__device__ __forceinline__ void stage_single_pv_group(
    const Qdq256Params& p, const uint8_t* v_sector, const int* table,
    const uint16_t* rounded, const unsigned* exact, int last, int length,
    uint4* values, uint16_t* probabilities) {
  constexpr int producers = 96;
  constexpr int slots = 4 * 128;
  constexpr int loads = (slots + producers - 1) / producers;
  const int worker = threadIdx.x - 32;
  const int first = max(0, last - 3) * 128;
  const int limit = (last + 1) * 128 - first;
  int pages[loads];
  uint64_t raw[loads];
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int slot = worker + i * producers;
    const int token = first + slot;
    pages[i] = slot < limit && token < length ? table[token / 16] : -1;
  }
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int slot = worker + i * producers;
    const int token = first + slot;
    raw[i] = pages[i] < 0
                 ? 0
                 : *reinterpret_cast<const uint64_t*>(
                       v_sector + int64_t(pages[i]) * p.v_batch_stride +
                       (token % 16) * 8);
    if (slot < limit) {
#pragma unroll
      for (int h = 0; h < Heads; ++h)
        probabilities[h * slots + slot] =
            rounded[h * (2 * p.score_stride) + token];
    }
  }
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int slot = worker + i * producers;
    if (slot < limit) values[slot] = decode_eight_values(raw[i], exact);
  }
}

template <int Heads>
__device__ __forceinline__ void warp_staged_single_pv(const Qdq256Params p,
                                                      int first, int length) {
  constexpr int slots = 4 * 128;
  __shared__ uint4 values[2][slots];
  __shared__ __align__(16) uint16_t probabilities[2][Heads * slots];
  __shared__ unsigned exact[256];
  const int tid = threadIdx.x;
  const int batch = blockIdx.z, head = blockIdx.y;
  const int col = 8 * (blockIdx.x - p.seqlen_q), pair = 2 * (tid % 4);
  const int64_t row = int64_t(first) * p.h + head;
  const int cap = (p.score_stride + 127) / 128;
  float* factors = p.factors + row * p.factor_stride;
  const uint16_t* rounded =
      probability_tail(p.scores + row * p.score_stride, length);
  const int* table =
      p.block_table + int64_t(batch) * p.block_table_batch_stride;
  const uint8_t* v_sector = static_cast<const uint8_t*>(p.v_ptr) +
                            (col / 16) * p.v_row_stride + (col % 16) * 16 +
                            (head / p.h_h_k_ratio) * p.v_head_stride;
  for (int i = tid; i < 256; i += 128) exact[i] = code_to_bf16(uint8_t(i));
  __syncthreads();

  int active = 0;
  const int last_tile = (length - 1) / 128;
  if (tid >= 32)
    stage_single_pv_group<Heads>(p, v_sector, table, rounded, exact, last_tile,
                                 length, values[0], probabilities[0]);
  __syncthreads();
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int last = last_tile; last >= 0; last -= 4) {
    if (tid >= 32) {
      if (last >= 4)
        stage_single_pv_group<Heads>(p, v_sector, table, rounded, exact,
                                     last - 4, length, values[active ^ 1],
                                     probabilities[active ^ 1]);
    } else {
      const int lo = max(0, last - 3);
      for (int tile = last; tile >= lo; --tile) {
        const int h = tid / 4;
        const float carry =
            h < Heads ? factors[h * p.factor_stride + cap + tile] : 0.f;
        d0 = __fmul_rn(d0, carry);
        d1 = __fmul_rn(d1, carry);
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
          const int offset = (tile - lo) * 128 + k;
          const uint2 b = load_value_fragment(values[active] + offset, tid);
          const uint16_t* a =
              probabilities[active] + (h % Heads) * slots + offset + pair;
          const unsigned a0 =
              h < Heads ? *reinterpret_cast<const unsigned*>(a) : 0u;
          const unsigned a2 =
              h < Heads ? *reinterpret_cast<const unsigned*>(a + 8) : 0u;
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%5}, {%7,%8}, {%0,%1,%2,%3};"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0), "r"(0), "r"(a2), "r"(b.x), "r"(b.y));
        }
      }
    }
    __syncthreads();
    active ^= 1;
  }
  if (tid < 4 * Heads) {
    float* stripe = factors + (tid / 4) * p.factor_stride + col;
    stripe[pair] = d0;
    stripe[pair + 1] = d1;
  }
}
