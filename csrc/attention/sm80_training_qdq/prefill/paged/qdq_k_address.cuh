#pragma once
#include <cute/tensor.hpp>
namespace qdq256_detail {
using namespace cute;
// Exact D256, BM64, LN128, four-warp SM80 QK copy layout. Four shared
// addresses replace separate live pointers for every K16/N16 fragment.
struct KCopy {
  unsigned b0, b1, b2, b3;
  template <class S>
  __device__ __forceinline__ void init(S const& src) {
    static_assert(decltype(size<0>(src))::value == 8);
    static_assert(decltype(size<1>(src))::value == 8);
    static_assert(decltype(size<2>(src))::value == 16);
    b0 = unsigned(__cvta_generic_to_shared(&src(0, 0, 0)));
    b1 = unsigned(__cvta_generic_to_shared(&src(0, 0, 1)));
    b2 = unsigned(__cvta_generic_to_shared(&src(0, 0, 2)));
    b3 = unsigned(__cvta_generic_to_shared(&src(0, 0, 3)));
  }
  template <int KI, class D>
  __device__ __forceinline__ void copy(D& dst) const {
    static_assert(KI >= 0 && KI < 16);
    static_assert(decltype(size<1>(dst))::value == 8);
    const unsigned base =
        KI % 4 == 0 ? b0 : (KI % 4 == 1 ? b1 : (KI % 4 == 2 ? b2 : b3));
    for_each(make_seq<8>{}, [&](auto n) {
      auto r = recast<uint32_t>(dst(_, n, Int<KI>{}));
      static_assert(decltype(size(r))::value == 4);
      constexpr int offset = (KI / 4) * 16384 + decltype(n)::value * 2048;
      asm volatile(
          "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4 + %5];"
          : "=r"(r(0)), "=r"(r(1)), "=r"(r(2)), "=r"(r(3))
          : "r"(base), "n"(offset));
    });
  }
};
}  // namespace qdq256_detail
