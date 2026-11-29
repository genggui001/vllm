// For head dimension 256 the training generic kernel sums each 64-key
// half-tile with one warp, then adds both partials to the running denominator.
template <bool SavedPeak>
__device__ void generic_short_denominator(const Qdq256Params& p, float* factors,
                                          const float* scores, int length,
                                          int output_index) {
  const int lane = threadIdx.x & 31;
  const int capacity = (p.score_stride + 127) / 128;
  float denominator = 0.f;
  float peak = -INFINITY;
  for (int tile = (length - 1) / 128; tile >= 0; --tile) {
    if constexpr (!SavedPeak) peak = fmaxf(peak, factors[tile]);
    denominator = __fmul_rn(denominator, factors[capacity + tile]);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int column = tile * 128 + half * 64 + lane;
      const float first = column < length ? scores[column] : 0.f;
      const float second = column + 32 < length ? scores[column + 32] : 0.f;
      float part = __fadd_rn(first, second);
#pragma unroll
      for (int step = 16; step > 0; step >>= 1)
        part = __fadd_rn(part, __shfl_xor_sync(0xffffffff, part, step));
      denominator = __fadd_rn(denominator, part);
    }
  }
  if (lane == 0) {
    if constexpr (SavedPeak) peak = factors[p.factor_stride - 1];
    float inv = denominator > 0.f ? __fdividef(1.f, denominator) : 0.f;
    factors[p.factor_stride - 1] = __fmul_rn(inv, *p.v_scale);
    float lse = -INFINITY;
    if (denominator > 0.f) {
      float log_den;
      asm("lg2.approx.ftz.f32 %0,%1;" : "=f"(log_den) : "f"(denominator));
      lse = __fsub_rn(__fadd_rn(peak, log_den), 8.f);
    }
    static_cast<float*>(p.softmax_lse_ptr)[output_index] = lse;
  }
}
