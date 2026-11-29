// A positive FP32 sum translates exactly by an even number of ULPs while
// both sequences stay strictly inside one binade (round-to-nearest-even).
// Probe both initial parities on each tile. Replay the original ordered
// additions whenever the integer translation cannot be proved valid.
__device__ __forceinline__ float native_tile_transfer_sum(
    const float* scores, const float* carries, int length,
    unsigned* transfer_count = nullptr, float* lane_sum = nullptr) {
  constexpr unsigned full_warp = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const int tile_slot = lane / 4;
  const int component = lane % 4;
  float den = 0.f;
  unsigned hits = 0;
  for (int last = (length - 1) / 128; last >= 0; last -= 8) {
    const int tile = last - tile_slot;
    const float carry = tile >= 0 ? carries[tile] : 1.f;
    float terms[32];
    float subtotal[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = tile * 128 + 8 * j + 2 * component;
      float2 pair = make_float2(0.f, 0.f);
      if (tile >= 0 && col + 1 < length)
        pair = *reinterpret_cast<const float2*>(scores + col);
      else if (tile >= 0 && col < length)
        pair.x = scores[col];
      terms[2 * j] = pair.x;
      terms[2 * j + 1] = pair.y;
      subtotal[j % 4] += pair.x + pair.y;
    }
    const float local_sum =
        (subtotal[0] + subtotal[1]) + (subtotal[2] + subtotal[3]);
    float guess = den;
    float start_guess = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int source = 4 * j + component;
      const float scaled =
          __fmul_rn(guess, __shfl_sync(full_warp, carry, source));
      if (tile_slot == j) start_guess = scaled;
      guess = __fadd_rn(scaled, __shfl_sync(full_warp, local_sum, source));
    }
    const unsigned even = __float_as_uint(start_guess) & ~1u;
    float lo = __uint_as_float(even);
    float hi = __uint_as_float(even + 1);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      lo = __fadd_rn(lo, terms[j]);
      hi = __fadd_rn(hi, terms[j]);
    }
#pragma unroll 1
    for (int j = 0; j < min(8, last + 1); ++j) {
      float result = 0.f;
      if (tile_slot == j) {
        const float start = __fmul_rn(den, carry);
        const unsigned a = __float_as_uint(start);
        const unsigned base = even + (a & 1u);
        const unsigned end = __float_as_uint(a & 1u ? hi : lo);
        const unsigned exponent = base >> 23;
        const unsigned limit = (exponent + 1u) << 23;
        // Unsigned subtraction is modulo 2^32. For validated inputs
        // the translated endpoint is within this same positive binade.
        const unsigned translated = a + (end - base);
        const unsigned first = exponent << 23;
        if (exponent > 0 && exponent < 255 && (a >> 23) == exponent &&
            base > first && a > first && end >= base && end < limit - 1 &&
            translated >= a && translated < limit - 1) {
          result = __uint_as_float(translated);
          ++hits;
        } else {
          result = start;
#pragma unroll
          for (int i = 0; i < 32; ++i) result = __fadd_rn(result, terms[i]);
        }
      }
      den = __shfl_sync(full_warp, result, 4 * j + component);
    }
  }
  if (transfer_count) *transfer_count = hits;
  if (lane_sum) *lane_sum = den;
  den = __fadd_rn(den, __shfl_xor_sync(full_warp, den, 2));
  return __fadd_rn(den, __shfl_xor_sync(full_warp, den, 1));
}
