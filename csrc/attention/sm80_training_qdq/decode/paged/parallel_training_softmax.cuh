// Compute P at the training tile's exact running maximum. Sum unquantized
// exponentials in the same four-lane order as the native forward before
// normalizing the MMA result.
__global__ void tile_probabilities(const Qdq256Params p) {
  const int batch = blockIdx.z, slot = blockIdx.y, head = slot % p.h,
            row = slot / p.h;
  const int start = p.cu_seqlens_q[batch],
            count = p.cu_seqlens_q[batch + 1] - start, len = p.seqused_k[batch];
  if (row >= count || len > p.score_stride || len <= 0) return;
  const int nt = (len + 127) / 128, tid = threadIdx.x;
  float* factors =
      p.factors + (int64_t(start + row) * p.h + head) * p.factor_stride;
  float* scores =
      p.scores + (int64_t(start + row) * p.h + head) * p.score_stride;
  __shared__ float warp_peak[4];
  for (int tile = blockIdx.x; tile < nt; tile += gridDim.x) {
    float old = -INFINITY;
    for (int t = tile + 1 + tid; t < nt; t += 128) old = fmaxf(old, factors[t]);
#pragma unroll
    for (int off = 16; off; off /= 2)
      old = fmaxf(old, __shfl_xor_sync(0xffffffff, old, off));
    if ((tid & 31) == 0) warp_peak[tid / 32] = old;
    __syncthreads();
    old = fmaxf(fmaxf(warp_peak[0], warp_peak[1]),
                fmaxf(warp_peak[2], warp_peak[3]));
    const float now = fmaxf(old, factors[tile]),
                safe = now == -INFINITY ? 0.f : now;
    const int cap = (p.score_stride + 127) / 128;
    if (tile == 0 && tid == 0 && cap >= 256) factors[p.factor_stride - 1] = now;
    if (tid == 0) factors[cap + tile] = exp2_qdq256(__fsub_rn(old, safe));
    const int col = tile * 128 + tid;
    if (col < len) {
      const float alpha = __fmul_rn(__fmul_rn(*p.q_scale, *p.k_scale), .0625f);
      const float s =
          col <= len - count + row
              ? __fmul_rn(__fmul_rn(scores[col], alpha), float(M_LOG2E))
              : -INFINITY;
      scores[col] = exp2_qdq256(__fadd_rn(__fsub_rn(s, safe), 8.f));
    }
    if (((p.seqlen_q == 1 && has_probability_tail(len, p.score_stride)) ||
         (p.seqlen_q == 4 && can_prefetch_rounded_probabilities(p, len)))) {
      const float prob = col < len ? scores[col] : 0.f;
      probability_tail(scores, len)[col] =
          uint16_t(quantized_probability_bits(prob) >> 16);
    }
    __syncthreads();
  }
}

__global__ void ordered_denominator(const Qdq256Params p) {
  const int b = blockIdx.z, head = blockIdx.x, row = blockIdx.y,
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
    generic_short_denominator<false>(p, f, score, len,
                                     head * p.total_q + start + row);
    return;
  }
  float den = 0.f, peak = -INFINITY;
  for (int t = (len - 1) / 128; t >= 0; --t) {
    peak = fmaxf(peak, f[t]);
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
    float inv = 0.f;
    if (den > 0) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(den));
    f[p.factor_stride - 1] = __fmul_rn(inv, *p.v_scale);
    static_cast<float*>(
        p.softmax_lse_ptr)[int64_t(head) * p.total_q + start + row] =
        den > 0 ? __fsub_rn(__fadd_rn(peak, __log2f(den)), 8.f) : -INFINITY;
  }
}
