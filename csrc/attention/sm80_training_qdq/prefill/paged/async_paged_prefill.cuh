// Each warp copies a 256-byte FP8 row from a vLLM page. Zero-fill invalid
// rows through cp.async without reading an out-of-range page-table entry.
template <bool ValueLayout = false, typename Params>
__device__ __forceinline__ void prefetch_paged_codes(
    const Params& p, uint8_t* shared_codes, const uint8_t* input, int batch,
    int head, int tile, int length, int64_t page_stride, int64_t row_stride,
    int64_t head_stride) {
  const int lane = threadIdx.x % 32;
  const int* table =
      p.block_table + int64_t(batch) * p.block_table_batch_stride;

  // All eight vLLM pages are present in an interior tile. A partial tile
  // still uses the predicated load and zero-fill below.
  if (blockDim.x == 256 && length - tile * 128 >= 128) {
    constexpr int warps_per_page = 1;
    constexpr int pages_at_once = 8 / warps_per_page;
    const int warp = threadIdx.x / 32;
    const int warp_row = warp % warps_per_page;
    const int page_lane = warp / warps_per_page;
    const int* page_list = table + tile * 8;
#pragma unroll
    for (int group = 0; group < warps_per_page; ++group) {
      const int slot = pages_at_once * group + page_lane;
      const int page = page_list[slot];
      const uint8_t* page_start =
          input + int64_t(page) * page_stride + int64_t(head) * head_stride;
#pragma unroll 2
      for (int token = warp_row; token < 16; token += warps_per_page) {
        const int row = slot * 16 + (ValueLayout ? lane % 16 : token);
        const int col = ValueLayout ? token * 16 + (lane / 16) * 8 : lane * 8;
        const uint8_t* src =
            page_start + int64_t(token) * row_stride + lane * 8;
        const int segment = ValueLayout ? (col ^ ((row & 15) * 8)) : col;
        const unsigned dst =
            __cvta_generic_to_shared(shared_codes + row * 256 + segment);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst),
                     "l"(src)
                     : "memory");
      }
    }
    return;
  }
  for (int physical_row = threadIdx.x / 32; physical_row < 128;
       physical_row += blockDim.x / 32) {
    const int row =
        ValueLayout ? (physical_row / 16) * 16 + (lane % 16) : physical_row;
    const int col =
        ValueLayout ? ((physical_row % 16) * 2 + (lane / 16)) * 8 : lane * 8;
    const int token = tile * 128 + row;
    const uint8_t* source = input;
    if (token < length) {
      const int page = table[token / 16];
      source +=
          int64_t(page) * page_stride +
          (ValueLayout ? (int64_t(col / 16) * row_stride +
                          ((col / 8) % 2) * 128 + (token % 16) * 8 + col % 8)
                       : (token % 16) * row_stride + col) +
          int64_t(head) * head_stride;
    }
    const unsigned shared_addr = __cvta_generic_to_shared(
        shared_codes + row * 256 +
        (ValueLayout ? (col ^ ((row & 15) * 8)) : col));
    const int bytes = token < length ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(shared_addr),
        "l"(source), "r"(bytes)
        : "memory");
  }
}

__device__ __forceinline__ uint2 normal_bf16_quartet(unsigned codes) {
  // Each normal BF16 word has low byte mantissa[3:0] << 4 and
  // high byte sign | (0x3c + magnitude[6:4]). No byte addition carries.
  const unsigned low = (codes << 4) & 0xf0f0f0f0u;
  const unsigned fields = (codes & 0x80808080u) | ((codes >> 4) & 0x07070707u);
  const unsigned high = fields + 0x3c3c3c3cu;
  return make_uint2(__byte_perm(low, high, 0x5140),
                    __byte_perm(low, high, 0x7362));
}

// The data is already in the original FP8 format. Expand it into the exact
// BF16 fragments expected by the training MMA, once the async group completes.
template <bool ValueLayout = false, typename Storage>
__device__ __forceinline__ void expand_prefetched_codes(const uint8_t* raw,
                                                        Storage& target) {
  const int col = (threadIdx.x % 32) * 8;
  for (int row = threadIdx.x / 32; row < 128; row += blockDim.x / 32) {
    const uint64_t bits = *reinterpret_cast<const uint64_t*>(
        raw + row * 256 + (ValueLayout ? (col ^ ((row & 15) * 8)) : col));
    const uint64_t magnitude = bits & 0x7f7f7f7f7f7f7f7full;
    constexpr uint64_t high = 0x8080808080808080ull;
    const uint64_t regular = (magnitude + 0x7878787878787878ull) &
                             ~(magnitude + 0x0101010101010101ull);
    if ((regular & high) == high) {
      const unsigned lo = static_cast<unsigned>(bits),
                     hi = static_cast<unsigned>(bits >> 32);
      const auto addr = target.layout()(cute::make_coord(row, col));
      const uint2 first = normal_bf16_quartet(lo);
      const uint2 second = normal_bf16_quartet(hi);
      *reinterpret_cast<uint4*>(target.data().get() + addr) =
          make_uint4(first.x, first.y, second.x, second.y);
      continue;
    }
    alignas(16) cutlass::bfloat16_t values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint8_t code = uint8_t(bits >> (8 * i));
      const auto half =
          __ushort_as_half(((code & 127) << 7) | ((code & 128) << 8));
      values[i] =
          cutlass::bfloat16_t((code & 127) == 127 ? __int_as_float(0x7fc00000)
                                                  : __half2float(half) * 256.f);
    }
    const auto offset = target.layout()(cute::make_coord(row, col));
    *reinterpret_cast<uint4*>(target.data().get() + offset) =
        *reinterpret_cast<const uint4*>(values);
  }
}
