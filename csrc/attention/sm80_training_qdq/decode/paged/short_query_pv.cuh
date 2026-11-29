// One warp owns eight output columns. Each accumulator follows the exact
// training MMA order.
__device__ __forceinline__ unsigned code_to_bf16(uint8_t byte) {
  const auto half = __ushort_as_half(((byte & 127) << 7) | ((byte & 128) << 8));
  const float value = (byte & 127) == 127 ? __int_as_float(0x7fc00000)
                                          : __half2float(half) * 256.f;
  return __float_as_uint(value) >> 16;
}

__device__ __forceinline__ unsigned quantized_probability_bits(float x) {
  unsigned bits = __float_as_uint(x);
  bits = (bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u;
  return x < .015625f ? __float_as_uint(nearbyintf(x * 512.f) * .001953125f)
                      : bits;
}
__device__ __forceinline__ unsigned probability_pair(const float* row, int col,
                                                     int len) {
  if (!row || col >= len) return 0;
  unsigned lo = quantized_probability_bits(row[col]) >> 16;
  unsigned hi = col + 1 < len
                    ? quantized_probability_bits(row[col + 1]) & 0xffff0000u
                    : 0;
  return lo | hi;
}

__device__ __forceinline__ unsigned value_pair(const Qdq256Params& p, int b,
                                               int first, int length,
                                               int column, int kh) {
  if (first >= length) return 0;
  const int page =
      p.block_table[int64_t(b) * p.block_table_batch_stride + first / 16];
  const auto* src =
      static_cast<const uint8_t*>(p.v_ptr) + int64_t(page) * p.v_batch_stride +
      int64_t(column / 16) * p.v_row_stride + int64_t(kh) * p.v_head_stride +
      ((column / 8) % 2) * 128 + (first % 16) * 8 + column % 8;
  // MMA pairs start at even K, hence neither pair crosses its 16-token page.
  return code_to_bf16(src[0]) |
         ((first + 1 < length ? code_to_bf16(src[8]) : 0u) << 16);
}

__global__ void ordered_column_pv(const Qdq256Params p) {
  const int b = blockIdx.z, head = blockIdx.y, first_q = p.cu_seqlens_q[b];
  const int qn = p.cu_seqlens_q[b + 1] - first_q, len = p.seqused_k[b];
  if (!len || !qn ||
      !fixed_training_uses_native(p.cu_seqlens_q, p.seqused_k, p.b, p.h,
                                  p.sm_count))
    return;
  const int lane = threadIdx.x, row = lane >> 2, pair = 2 * (lane & 3),
            start_col = 8 * blockIdx.x;
  const int tidx = (first_q + row) * p.h + head;
  const float* prob =
      row < qn ? p.scores + int64_t(tidx) * p.score_stride : nullptr;
  const float* scale =
      row < qn ? p.factors + int64_t(tidx) * p.factor_stride : nullptr;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int tile = (len - 1) / 128; tile >= 0; --tile) {
    float carry = scale ? scale[(p.score_stride + 127) / 128 + tile] : 0.f;
    d0 = __fmul_rn(d0, carry);
    d1 = __fmul_rn(d1, carry);
// Rows eight and above always contain padding (max query length is four).
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
      int first = 128 * tile + k + pair;
      unsigned a0 = probability_pair(prob, first, len),
               a2 = probability_pair(prob, first + 8, len);
      unsigned b0 =
          value_pair(p, b, first, len, start_col + row, head / p.h_h_k_ratio);
      unsigned b1 = value_pair(p, b, first + 8, len, start_col + row,
                               head / p.h_h_k_ratio);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%5}, {%7,%8}, {%0,%1,%2,%3};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(a0), "r"(0), "r"(a2), "r"(b0), "r"(b1));
    }
  }
  if (row < qn) {
    auto* out = static_cast<cutlass::bfloat16_t*>(p.o_ptr) +
                int64_t(first_q + row) * p.o_row_stride +
                head * p.o_head_stride + start_col + pair;
    float norm = scale[p.factor_stride - 1];
    out[0] = cutlass::bfloat16_t(__fmul_rn(d0, norm));
    out[1] = cutlass::bfloat16_t(__fmul_rn(d1, norm));
  }
}
