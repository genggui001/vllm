// Expand a pair of ordinary E4M3 bytes directly into the two exact BF16 words.
template <unsigned selector>
__device__ __forceinline__ unsigned normal_value_pair(unsigned bytes) {
  const unsigned lanes = __byte_perm(bytes, 0u, selector);
  const unsigned sign = (lanes & 0x00800080u) << 8;
  const unsigned magnitude = (lanes & 0x007f007fu) << 4;
  return sign | (0x3c003c00u + magnitude);
}

__device__ __forceinline__ uint4 decode_eight_values(uint64_t raw,
                                                     const unsigned* exact) {
  constexpr uint64_t high = 0x8080808080808080ull;
  const uint64_t magnitude = raw & 0x7f7f7f7f7f7f7f7full;
  // Per-byte sums fit without carries. The high bit remains only for
  // magnitudes 8..126.
  const uint64_t range = (magnitude + 0x7878787878787878ull) &
                         ~(magnitude + 0x0101010101010101ull);
  if ((range & high) != high) return decode_value_row(raw, exact);
  const unsigned lo = static_cast<unsigned>(raw);
  const unsigned hi = static_cast<unsigned>(raw >> 32);
  return make_uint4(
      normal_value_pair<0x4140>(lo), normal_value_pair<0x4342>(lo),
      normal_value_pair<0x4140>(hi), normal_value_pair<0x4342>(hi));
}

__device__ __forceinline__ void overlap_denominator(const Qdq256Params p) {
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
  float den = 0.f;
  for (int t = (len - 1) / 128; t >= 0; --t) {
    den = __fmul_rn(den, f[cap + t]);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int col = t * 128 + (i / 2) * 8 + 2 * lane + (i % 2);
      den = __fadd_rn(den, col < len ? score[col] : 0.f);
    }
  }
  den = __fadd_rn(den, __shfl_xor_sync(0xffffffff, den, 2));
  den = __fadd_rn(den, __shfl_xor_sync(0xffffffff, den, 1));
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

__device__ __forceinline__ void overlap_raw_pv(const Qdq256Params p) {
  const int b = blockIdx.z, head = blockIdx.y, first = p.cu_seqlens_q[b],
            qn = p.cu_seqlens_q[b + 1] - first;
  const int length = p.seqused_k[b];
  if (length > p.score_stride || !length || !qn) return;
  constexpr int chunk = 4, rows = 128 * chunk;
  __shared__ unsigned value_bits[256];
  __shared__ uint4 values[rows];
  __shared__ uint16_t probabilities[4][rows];
  const int tid = threadIdx.x, lane = tid & 31, m = lane / 4,
            pair = (lane % 4) * 2, first_col = 8 * (blockIdx.x - p.seqlen_q);
  for (unsigned code = tid; code < 256; code += blockDim.x)
    value_bits[code] = code_to_bf16(static_cast<uint8_t>(code));
  __syncthreads();
  const int cap = (p.score_stride + 127) / 128;
  const int64_t id = int64_t(first + m) * p.h + head;
  const float* factor = m < qn ? p.factors + id * p.factor_stride : nullptr;
  const bool use_tail =
      p.seqlen_q == 1 && has_probability_tail(length, p.score_stride);
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int last = (length - 1) / 128; last >= 0; last -= chunk) {
    const int lo = max(0, last - chunk + 1), count = last - lo + 1;
    int pages[chunk];
    uint64_t packed[chunk];
#pragma unroll
    for (int t = 0; t < chunk; ++t) {
      const int token = (lo + t) * 128 + tid;
      pages[t] = t < count && token < length
                     ? p.block_table[int64_t(b) * p.block_table_batch_stride +
                                     token / 16]
                     : -1;
    }
#pragma unroll
    for (int t = 0; t < chunk; ++t) {
      packed[t] = 0;
      if (pages[t] >= 0) {
        const auto* ptr = static_cast<const uint8_t*>(p.v_ptr) +
                          int64_t(pages[t]) * p.v_batch_stride +
                          (first_col / 16) * p.v_row_stride +
                          (head / p.h_h_k_ratio) * p.v_head_stride +
                          (first_col % 16) * 16 + (tid % 16) * 8;
        packed[t] = *reinterpret_cast<const uint64_t*>(ptr);
      }
    }
#pragma unroll
    for (int t = 0; t < chunk; ++t) {
      if (t < count)
        values[t * 128 + tid] = decode_eight_values(packed[t], value_bits);
    }
    if (!use_tail) {
      for (int r = 0; r < qn; ++r) {
        const auto* score =
            p.scores + (int64_t(first + r) * p.h + head) * p.score_stride;
#pragma unroll
        for (int t = 0; t < chunk; ++t) {
          const int token = (lo + t) * 128 + tid;
          if (t < count)
            probabilities[r][t * 128 + tid] =
                token < length
                    ? uint16_t(quantized_probability_bits(score[token]) >> 16)
                    : 0;
        }
      }
    } else {
      for (int r = 0; r < qn; ++r) {
        const float* score =
            p.scores + (int64_t(first + r) * p.h + head) * p.score_stride;
#pragma unroll
        for (int t = 0; t < chunk; ++t)
          if (t < count)
            probabilities[r][128 * t + tid] =
                probability_tail(score, length)[128 * (lo + t) + tid];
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
    float* raw = p.factors + id * p.factor_stride + first_col + pair;
    raw[0] = d0;
    raw[1] = d1;
  }
}

// The probability kernel has consumed the per-tile maxima before this launch.
// Keep raw FP32 PV in those slots. The carry factors remain in the second half.
__global__ void denominator_and_pv(const Qdq256Params p) {
  if (blockIdx.x < p.seqlen_q) {
    if (threadIdx.x < 32) overlap_denominator(p);
  } else {
    overlap_raw_pv(p);
  }
}

__global__ void normalize_raw_pv(const Qdq256Params p) {
  const int b = blockIdx.z;
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const int first = p.cu_seqlens_q[b];
  const int length = p.seqused_k[b];
  if (row >= p.cu_seqlens_q[b + 1] - first || length <= 0 ||
      length > p.score_stride)
    return;
  const float* raw =
      p.factors + (int64_t(first + row) * p.h + head) * p.factor_stride;
  auto* out = static_cast<cutlass::bfloat16_t*>(p.o_ptr) +
              int64_t(first + row) * p.o_row_stride + head * p.o_head_stride;
  const int col = 2 * threadIdx.x;
  const float scale = raw[p.factor_stride - 1];
  out[col] = cutlass::bfloat16_t(__fmul_rn(scale, raw[col]));
  out[col + 1] = cutlass::bfloat16_t(__fmul_rn(scale, raw[col + 1]));
}
