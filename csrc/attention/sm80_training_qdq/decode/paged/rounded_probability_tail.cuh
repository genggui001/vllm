// The raw denominator reads [0, length). The second range is temporary
// FP8-rounded probability in the BF16 representation consumed by the original
// SM80 MMA.
__device__ __forceinline__ int probability_tail_offset(int length) {
  return (length + 127) & ~127;
}

__device__ __forceinline__ bool has_probability_tail(int length, int width) {
  const int rounded = probability_tail_offset(length);
  return (width + 127) / 128 >= 256 && rounded + rounded / 2 <= width;
}

__device__ __forceinline__ uint16_t* probability_tail(float* scores,
                                                      int length) {
  return reinterpret_cast<uint16_t*>(scores + probability_tail_offset(length));
}

__device__ __forceinline__ const uint16_t* probability_tail(const float* scores,
                                                            int length) {
  return reinterpret_cast<const uint16_t*>(scores +
                                           probability_tail_offset(length));
}

__device__ __forceinline__ bool can_prefetch_rounded_probabilities(
    const Qdq256Params p, int length) {
  return (reinterpret_cast<uintptr_t>(p.scores) & 15u) == 0 &&
         (p.score_stride & 3) == 0 &&
         has_probability_tail(length, p.score_stride);
}
