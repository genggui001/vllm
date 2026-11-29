// Stage all eight decoded values in a 16-byte row, the alignment required by
// ldmatrix.
__device__ __forceinline__ uint4 decode_value_row(uint64_t raw,
                                                  const unsigned* table) {
  uint32_t pairs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned lo = table[uint8_t(raw >> (16 * i))];
    const unsigned hi = table[uint8_t(raw >> (16 * i + 8))];
    pairs[i] = lo | (hi << 16);
  }
  return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// A row contains eight consecutive output columns. Lanes 0..7 and 8..15
// supply the shared row addresses for the two 8x8 tiles of the MMA B operand.
__device__ __forceinline__ uint2 load_value_fragment(const uint4* first_row,
                                                     int lane) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(first_row + (lane & 15)));
  uint2 result;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
               : "=r"(result.x), "=r"(result.y)
               : "r"(address)
               : "memory");
  return result;
}
