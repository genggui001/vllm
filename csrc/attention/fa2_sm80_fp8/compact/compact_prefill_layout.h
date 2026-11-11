#pragma once
#include <cstdint>

namespace FLASH_NAMESPACE {
constexpr int kSm80CompactMinQuery = 512;
constexpr int kSm80CompactMaxBatch = 256;

struct Sm80CompactLayout {
  int64_t table_offset;
  int64_t descriptor_offset;
  int64_t k_offset;
  int64_t v_offset;
  int64_t page_capacity;
};

// The caller validates nonnegative dimensions, B<=256, Hq/Hkv/D=8/4/256,
// int32 tile bounds and a budget<=2GiB before this integer-only calculation.
inline Sm80CompactLayout sm80_compact_layout(int64_t total_q, int64_t batch,
                                             int64_t pages, int64_t budget) {
  const auto aligned = [](int64_t bytes) { return (bytes + 255) / 256 * 256; };
  constexpr int64_t one_kv_page_bytes = 16LL * 4 * 256 * 2;
  Sm80CompactLayout result{};
  // Preserve the old conservative Q+LSE allowance; LSE actually owns storage.
  result.table_offset = aligned(total_q * 8 * (256 * 2 + 4));
  result.descriptor_offset = result.table_offset + aligned(batch * pages * 4);
  result.k_offset = result.descriptor_offset + aligned((batch + 2) * 8);
  result.page_capacity = budget < result.k_offset ? 0
                                                  : (budget - result.k_offset) /
                                                        (2 * one_kv_page_bytes);
  result.v_offset = result.k_offset + result.page_capacity * one_kv_page_bytes;
  return result;
}
}  // namespace FLASH_NAMESPACE
