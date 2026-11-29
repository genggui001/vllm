#include "matrix_load_values.cuh"
// Four warps collect several contiguous KV tiles before the owning warp folds
// them in training order.
__global__ void cooperative_column_pv(const Qdq256Params p) {
  const int b = blockIdx.z, head = blockIdx.y, first = p.cu_seqlens_q[b],
            qn = p.cu_seqlens_q[b + 1] - first;
  const int length = p.seqused_k[b];
  if (length > p.score_stride || !length || !qn) return;
  constexpr int chunk = 4, rows = 128 * chunk;
  __shared__ unsigned value_bits[256];
  __shared__ uint4 values[rows];
  __shared__ uint16_t probabilities[4][rows];
  const int tid = threadIdx.x, lane = tid & 31, m = lane / 4,
            pair = (lane % 4) * 2, first_col = 8 * blockIdx.x;
  for (unsigned code = tid; code < 256; code += blockDim.x)
    value_bits[code] = code_to_bf16(static_cast<uint8_t>(code));
  __syncthreads();
  const int cap = (p.score_stride + 127) / 128;
  const int64_t id = int64_t(first + m) * p.h + head;
  const float* factor = m < qn ? p.factors + id * p.factor_stride : nullptr;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int last = (length - 1) / 128; last >= 0; last -= chunk) {
    const int lo = max(0, last - chunk + 1), count = last - lo + 1;
    for (int t = 0; t < count; ++t) {
      const int local = t * 128 + tid, token = (lo + t) * 128 + tid;
      uint64_t raw = 0;
      if (token < length) {
        const int pg =
            p.block_table[int64_t(b) * p.block_table_batch_stride + token / 16];
        const auto* v = static_cast<const uint8_t*>(p.v_ptr) +
                        int64_t(pg) * p.v_batch_stride +
                        (first_col / 16) * p.v_row_stride +
                        (first_col % 16) * 16 + (token % 16) * 8 +
                        (head / p.h_h_k_ratio) * p.v_head_stride;
        raw = *reinterpret_cast<const uint64_t*>(v);
      }
      values[local] = decode_value_row(raw, value_bits);
      for (int r = 0; r < qn; ++r) {
        const auto* score =
            p.scores + (int64_t(first + r) * p.h + head) * p.score_stride;
        probabilities[r][local] =
            token < length
                ? uint16_t(quantized_probability_bits(score[token]) >> 16)
                : 0;
      }
    }
    __syncthreads();
    if (tid < 32) {
      for (int tile = last; tile >= lo; --tile) {
        float carry = factor ? factor[cap + tile] : 0.f;
        d0 = __fmul_rn(d0, carry);
        d1 = __fmul_rn(d1, carry);
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
          const int index = (tile - lo) * 128 + k + pair;
          unsigned a0 = 0, a2 = 0;
          if (m < qn) {
            a0 = unsigned(probabilities[m][index]) |
                 (unsigned(probabilities[m][index + 1]) << 16);
            a2 = unsigned(probabilities[m][index + 8]) |
                 (unsigned(probabilities[m][index + 9]) << 16);
          }
          const uint2 fragment =
              load_value_fragment(values + (tile - lo) * 128 + k, lane);
          const unsigned b0 = fragment.x, b1 = fragment.y;
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%5}, {%7,%8}, {%0,%1,%2,%3};"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0), "r"(0), "r"(a2), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }
  if (tid < 32 && m < qn) {
    auto* out = static_cast<cutlass::bfloat16_t*>(p.o_ptr) +
                (int64_t(first + m) * p.o_row_stride) + head * p.o_head_stride +
                first_col + pair;
    float scale = factor[p.factor_stride - 1];
    out[0] = cutlass::bfloat16_t(__fmul_rn(scale, d0));
    out[1] = cutlass::bfloat16_t(__fmul_rn(scale, d1));
  }
}
