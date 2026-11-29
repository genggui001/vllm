#pragma once
#include "params.h"
#include <cute/tensor.hpp>
#include <cutlass/bfloat16.h>
#include <math_constants.h>

namespace qdq_cuda {
using namespace cute;
using BF = cutlass::bfloat16_t;
using Atom = MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>;
template <int M, int N>
using Mma = TiledMMA<Atom, Layout<Shape<Int<M>, Int<N>, _1>>,
                     Tile<Int<16 * M>, Int<16 * N>, _16>>;
template <int C>
using RowAtom =
    decltype(composition(Swizzle<(C >= 64 ? 3 : 2), 3, 3>{},
                         Layout<Shape<_8, Int<(C >= 64 ? 64 : 32)>>,
                                Stride<Int<(C >= 64 ? 64 : 32)>, _1>>{}));
template <int R, int C>
using Mat = decltype(tile_to_shape(RowAtom<C>{}, Shape<Int<R>, Int<C>>{}));
template <int R, int C>
using Trans = decltype(composition(
    Mat<R, C>{}, Layout<Shape<Int<C>, Int<R>>, Stride<Int<R>, _1>>{}));
using NormalCopy = Copy_Atom<SM75_U32x4_LDSM_N, BF>;
using TransCopy = Copy_Atom<SM75_U16x8_LDSM_T, BF>;

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float lg2(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float quant_p(float x) {
  unsigned b = __float_as_uint(x);
  float normal =
      __uint_as_float((b + 0x7ffffu + ((b >> 20) & 1u)) & 0xfff00000u);
  return x < 0.015625f ? __fsub_rn(__fadd_rn(x, 16384.f), 16384.f) : normal;
}
__device__ __forceinline__ float quant_qkv(float x) {
  float a = fminf(fabsf(x), 448.f);
  unsigned b = __float_as_uint(a);
  float normal = fminf(
      __uint_as_float((b + 0x7ffffu + ((b >> 20) & 1u)) & 0xfff00000u), 448.f);
  float y = a < 0.015625f
                ? __fmul_rn(nearbyintf(__fmul_rn(a, 512.f)), 1.f / 512.f)
                : normal;
  return isnan(x) ? x
                  : __uint_as_float(__float_as_uint(y) |
                                    (__float_as_uint(x) & 0x80000000u));
}
__device__ __forceinline__ bool lengths(const QdqCudaParams& p, int b, int& qs,
                                        int& ks, int& qn, int& kn) {
  qs = p.cq ? p.cq[b] : b * p.maxq;
  ks = p.ck ? p.ck[b] : b * p.maxk;
  int qe = p.cq ? p.cq[b + 1] : qs + p.maxq,
      ke = p.ck ? p.ck[b + 1] : ks + p.maxk;
  qn = qe - qs;
  kn = ke - ks;
  return qs >= 0 && ks >= 0 && qe >= qs && ke >= ks && qe <= p.tq &&
         ke <= p.tk && qn <= p.maxq && kn <= p.maxk;
}
template <bool Extras>
__device__ __forceinline__ float score(float x, float alpha, int m, int n,
                                       int qn, int kn, float slope,
                                       const QdqCudaParams& p, float& deriv) {
  float raw = __fmul_rn(x, alpha);
  deriv = 1.f;
  if constexpr (Extras) {
    if (p.softcap > 0) {
      float t = __fsub_rn(
          __fdividef(
              2.f,
              __fadd_rn(1.f, ex2(__fmul_rn(
                                 __fmul_rn(2.f, -__fdividef(raw, p.softcap)),
                                 1.4426950408889634f)))),
          1.f);
      raw = __fmul_rn(p.softcap, t);
      deriv = __fmaf_rn(-t, t, 1.f);
    }
    if (p.slopes)
      raw = __fsub_rn(raw, __fmul_rn(slope, float(abs(m + kn - qn - n))));
  }
  bool ok = m < qn && n < kn && (!p.causal || n <= m + kn - qn);
  if constexpr (Extras)
    ok = ok && (p.wl < 0 || n >= m + kn - qn - p.wl) &&
         (p.wr < 0 || n <= m + kn - qn + p.wr);
  return ok ? __fmul_rn(raw, 1.4426950408889634f) : -CUDART_INF_F;
}
// Preserve Triton's Philox4x32-10 counter mapping, including uint32 wraparound.
__device__ __forceinline__ bool keep(const QdqCudaParams& p, int h, int m,
                                     int n) {
  if (p.dropout == 0.f) return true;
  uint64_t seed = *p.seed;
  uint32_t c0 = (uint32_t)(((uint64_t)h * p.tq + m) * p.maxk + n), c1 = 0,
           c2 = 0, c3 = 0, k0 = seed, k1 = seed >> 32;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    uint32_t a = c0, b = c2;
    c0 = __umulhi(0xCD9E8D57u, b) ^ c1 ^ k0;
    c2 = __umulhi(0xD2511F53u, a) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * b;
    c3 = 0xD2511F53u * a;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  uint32_t magnitude = (c0 & 0x80000000u) ? ~c0 : c0;
  return __fmul_rn(float(magnitude), 4.6566127342e-10f) >= p.dropout;
}
template <int R, int C, int Threads, bool Padded>
__device__ __forceinline__ void stage(BF* dst, const BF* src, int row0,
                                      int length, int heads, int h, int d) {
  // Both variants are built ahead of time; only head dimension selects them.
  // Preserve the existing full-dimension instruction path without column masks.
  if constexpr (Padded) {
    if ((d & 7) == 0 && ((uintptr_t)src & 15u) == 0) {
#pragma unroll
      for (int i = threadIdx.x * 8; i < R * C; i += Threads * 8) {
        unsigned row = unsigned(i) / C, col = unsigned(i) % C;
        unsigned sm =
            unsigned(__cvta_generic_to_shared(dst + Mat<R, C>{}(row, col)));
        const BF* g = src + ((int64_t)(row0 + row) * heads + h) * d + col;
        int bytes = row0 + row < length && col < d ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(sm),
                     "l"(g), "r"(bytes)
                     : "memory");
      }
    } else {
#pragma unroll
      for (int i = threadIdx.x; i < R * C; i += Threads) {
        unsigned row = unsigned(i) / C, col = unsigned(i) % C;
        dst[Mat<R, C>{}(row, col)] =
            (row0 + row < length && col < d)
                ? src[((int64_t)(row0 + row) * heads + h) * d + col]
                : BF(0.f);
      }
    }
  } else {
    if (d == C && ((uintptr_t)src & 15u) == 0) {
#pragma unroll
      for (int i = threadIdx.x * 8; i < R * C; i += Threads * 8) {
        unsigned row = unsigned(i) / C, col = unsigned(i) % C;
        unsigned sm =
            unsigned(__cvta_generic_to_shared(dst + Mat<R, C>{}(row, col)));
        const BF* g = src + ((int64_t)(row0 + row) * heads + h) * d + col;
        int bytes = row0 + row < length ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(sm),
                     "l"(g), "r"(bytes)
                     : "memory");
      }
    } else {
#pragma unroll
      for (int i = threadIdx.x; i < R * C; i += Threads) {
        unsigned row = unsigned(i) / C, col = unsigned(i) % C;
        dst[Mat<R, C>{}(row, col)] =
            (row0 + row < length && col < d)
                ? src[((int64_t)(row0 + row) * heads + h) * d + col]
                : BF(0.f);
      }
    }
  }
}
__device__ __forceinline__ void wait_copy() {
  asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
}
template <class MM, class CA, class CB, class SA, class SB, class ACC>
__device__ __forceinline__ void stream_ss(MM mma, CA copy_a, CB copy_b, SA sa,
                                          SB sb, ACC& acc) {
  auto thr = mma.get_slice(threadIdx.x);
  auto shape_a = shape(thr.partition_fragment_A(sa));
  auto shape_b = shape(thr.partition_fragment_B(sb));
  auto a = make_tensor<BF>(make_shape(get<0>(shape_a), get<1>(shape_a), _1{}));
  auto b = make_tensor<BF>(make_shape(get<0>(shape_b), get<1>(shape_b), _1{}));
  auto ta = copy_a.get_slice(threadIdx.x);
  auto tb = copy_b.get_slice(threadIdx.x);
  auto from_a = ta.partition_S(sa);
  auto from_b = tb.partition_S(sb);
  auto to_a = ta.retile_D(a);
  auto to_b = tb.retile_D(b);
#pragma unroll
  for (int ki = 0; ki < size<2>(from_a); ++ki) {
    cute::copy(copy_a, from_a(_, _, ki), to_a(_, _, _0{}));
    cute::copy(copy_b, from_b(_, _, ki), to_b(_, _, _0{}));
    cute::gemm(mma, a(_, _, _0{}), b(_, _, _0{}), acc);
  }
}
template <class Layout, class R, class Coords>
__device__ __forceinline__ void store_pairs(BF* dst, const R& r,
                                            const Coords& coords) {
#pragma unroll
  for (int i = 0; i < size(r); i += 2) {
    unsigned address = unsigned(
        __cvta_generic_to_shared(dst + Layout{}(unsigned(get<0>(coords(i))),
                                                unsigned(get<1>(coords(i))))));
    unsigned value = unsigned(r(i).raw()) | (unsigned(r(i + 1).raw()) << 16);
    asm volatile("st.shared.b32 [%0],%1;" ::"r"(address), "r"(value)
                 : "memory");
  }
}
inline bool extras(const QdqCudaParams& p) {
  return p.softcap > 0 || p.slopes || p.dropout > 0 || p.wl >= 0 ||
         (!p.causal && p.wr >= 0);
}
}  // namespace qdq_cuda
