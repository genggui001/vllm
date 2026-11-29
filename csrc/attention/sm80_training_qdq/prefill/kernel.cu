#include "fixed_paged_tiles.cuh"
using namespace qdq_cuda;

template <int BD, bool Extras, bool Padded, int SN = 256, bool ReuseKV = false,
          int LogicalN = 0>
__global__ __launch_bounds__(128) void fwd_kernel(FixedPagedParams p) {
  if (checkpoint_uses_native(p.lengths[blockIdx.z], p.sm_count)) return;
  constexpr int BM = 32;
  const int logical_n = LogicalN ? LogicalN : p.ln;
  constexpr int probability_groups = LogicalN == 128 && BD > 128 ? 4 : 8;
  int b = blockIdx.z, h = blockIdx.y;
  int qs = p.cq[b], qn = p.cq[b + 1] - qs, kn = p.lengths[b];
  if (qs < 0 || qs > p.tq || qn < 0 || qn > p.tq - qs || qn > p.maxq ||
      kn < 0 || kn > p.maxk)
    return;
  int mbase = ((p.maxq + BM - 1) / BM - 1 - blockIdx.x) * BM;
  if (mbase >= qn) return;
  extern __shared__ __align__(16) unsigned char storage[];
  BF* sq = (BF*)storage;
  BF* sk = sq + BM * BD;
  BF* sv = ReuseKV ? sk : sk + 64 * BD;
  BF* sp = sv + 64 * BD;
  float* scores = (float*)(sp + BM * 64);
  float4* state = (float4*)(scores + BM * SN);
  auto sQ = make_tensor(make_smem_ptr(sq), Mat<BM, BD>{});
  auto sK = make_tensor(make_smem_ptr(sk), Mat<64, BD>{});
  auto sVt = make_tensor(make_smem_ptr(sv), Trans<64, BD>{});
  auto sP = make_tensor(make_smem_ptr(sp), Mat<BM, 64>{});
  Mma<2, 2> prod;
  Mma<1, 4> cons;
  auto pc = prod.get_slice(threadIdx.x)
                .partition_C(make_identity_tensor(Shape<Int<BM>, _64>{}));
  auto cc = cons.get_slice(threadIdx.x)
                .partition_C(make_identity_tensor(Shape<Int<BM>, Int<BD>>{}));
  auto pa = make_tiled_copy_A(NormalCopy{}, prod);
  auto pb = make_tiled_copy_B(NormalCopy{}, prod);
  auto ca = make_tiled_copy_A(NormalCopy{}, cons);
  auto cb = make_tiled_copy_B(TransCopy{}, cons);
  auto out = make_tensor<float>(shape(cc));
  clear(out);
  if (threadIdx.x < BM)
    state[threadIdx.x] = make_float4(-CUDART_INF_F, 0.f, 0.f, 0.f);
  fixed_paged::stage<BM, true>(sq, p, p.q, b, h, mbase, qn);
  float alpha = __fmul_rn(__fmul_rn(*p.qs, *p.ks), p.scale), vs = *p.vs;
  float slope = Extras && p.slopes ? p.slopes[b * p.slope_batch + h] : 0.f;
  int end = p.causal ? min(kn, max(0, mbase + BM + kn - qn)) : kn;
  for (int tile = (end + logical_n - 1) / logical_n - 1; tile >= 0; --tile) {
    // Materialize just one logical FP8 tile, shared only inside this CTA.
    for (int sub = 0; sub < (logical_n + 63) / 64; ++sub) {
      int nbase = tile * logical_n + sub * 64;
      fixed_paged::stage<64, false>(sk, p, p.k, b, h, nbase,
                                    min(kn, (tile + 1) * logical_n));
      auto acc = make_tensor<float>(shape(pc));
      clear(acc);
      stream_ss(prod, pa, pb, sQ, sK, acc);
#pragma unroll
      for (int i = 0; i < size(acc); ++i) {
        int r = get<0>(pc(i)), c = get<1>(pc(i));
        float derivative;
        float sc = score<Extras>(acc(i), alpha, mbase + r, nbase + c, qn, kn,
                                 slope, p, derivative);
        scores[r * SN + sub * 64 + c] =
            sub * 64 + c < logical_n ? sc : -CUDART_INF_F;
      }
      __syncthreads();
    }
    // One warp per row; repeat over eight rows. Fixed reduction widths.
    for (int row = threadIdx.x / 32; row < BM; row += 4) {
      int lane = threadIdx.x % 32;
      float mx = -CUDART_INF_F;
      float probs[8];
#pragma unroll
      for (int j = 0; j < probability_groups; ++j)
        mx = fmaxf(mx, lane + j * 32 < logical_n
                           ? scores[row * SN + lane + j * 32]
                           : -CUDART_INF_F);
#pragma unroll
      for (int step = 16; step > 0; step /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, step));
      float4 old = state[row];
      mx = fmaxf(old.x, mx);
      float safe = mx == -CUDART_INF_F ? 0.f : mx;
      float factor = ex2(__fsub_rn(old.x, safe));
#pragma unroll
      for (int j = 0; j < probability_groups; ++j) {
        int c = lane + j * 32;
        float sc = c < logical_n ? scores[row * SN + c] : -CUDART_INF_F;
        probs[j] = ex2(__fadd_rn(__fsub_rn(sc, safe), 8.f));
        if (c < logical_n)
          scores[row * SN + c] =
              (Extras && !keep(p, h, qs + mbase + row, tile * logical_n + c))
                  ? 0.f
                  : quant_p(probs[j]);
      }
      float sum = __fmul_rn(old.y, factor);
      if constexpr (BD > 128) {
// Constant indices keep each probability in a register. The
// uniform guard preserves the original logical-tile sum order.
#pragma unroll
        for (int sub = 0; sub < 4; ++sub)
          if (sub < (logical_n + 63) / 64) {
            float part = __fadd_rn(probs[sub * 2], probs[sub * 2 + 1]);
#pragma unroll
            for (int step = 16; step > 0; step /= 2)
              part = __fadd_rn(part, __shfl_xor_sync(0xffffffff, part, step));
            sum = __fadd_rn(sum, part);
          }
      } else {
#pragma unroll
        for (int step = 4; step > 0; step /= 2) {
#pragma unroll
          for (int j = 0; j < step; ++j)
            probs[j] = __fadd_rn(probs[j], probs[j + step]);
        }
        float part = probs[0];
#pragma unroll
        for (int step = 16; step > 0; step /= 2)
          part = __fadd_rn(part, __shfl_xor_sync(0xffffffff, part, step));
        sum = __fadd_rn(sum, part);
      }
      // Every lane must finish reading old shared state before lane 0
      // overwrites it. Warp shuffles do not order shared memory accesses.
      __syncwarp();
      if (lane == 0) {
        state[row] = make_float4(mx, sum, factor, 0.f);
        if (p.history && mbase + row < qn)
          p.history[((int64_t)tile * p.hq + h) * p.tq + qs + mbase + row] = mx;
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < size(out); ++i)
      out(i) = __fmul_rn(out(i), state[int(get<0>(cc(i)))].z);
    for (int sub = 0; sub < (logical_n + 63) / 64; ++sub) {
      for (int i = threadIdx.x; i < BM * 64; i += 128) {
        int r = i / 64, c = i % 64;
        sp[Mat<BM, 64>{}(r, c)] =
            BF(sub * 64 + c < logical_n ? scores[r * SN + sub * 64 + c] : 0.f);
      }
      fixed_paged::stage<64, false, true>(sv, p, p.v, b, h,
                                          tile * logical_n + sub * 64,
                                          min(kn, (tile + 1) * logical_n));
      stream_ss(cons, ca, cb, sP, sVt, out);
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < size(out); ++i) {
    int r = get<0>(cc(i)), d = get<1>(cc(i)), m = mbase + r;
    if (m < qn && d < p.d) {
      float denom = state[r].y;
      float inv = denom > 0 ? __fdividef(1.f, denom) : 0.f;
      float value =
          __fmul_rn(out(i), __fdividef(__fmul_rn(inv, vs), 1.f - p.dropout));
      int64_t off = ((int64_t)(qs + m) * p.hq + h) * p.d + d;
      ((BF*)p.out)[off] = BF(value);
      if (p.out32) p.out32[off] = value;
    }
  }
  if (threadIdx.x < BM && mbase + threadIdx.x < qn) {
    float4 f = state[threadIdx.x];
    p.lse[(int64_t)h * p.tq + qs + mbase + threadIdx.x] =
        f.y > 0 ? __fsub_rn(__fadd_rn(f.x, lg2(f.y)), 8.f) : -CUDART_INF_F;
  }
}
template <int BD, bool Extras, bool Padded, int SN = 256, bool ReuseKV = false>
cudaError_t launch_fwd(const FixedPagedParams& p, cudaStream_t s) {
  constexpr int smem = 2 * (32 * BD + (ReuseKV ? 1 : 2) * 64 * BD + 32 * 64) +
                       32 * SN * 4 + 32 * 16;
  auto fn = p.ln == 128 ? fwd_kernel<BD, Extras, Padded, SN, ReuseKV, 128>
                        : fwd_kernel<BD, Extras, Padded, SN, ReuseKV, 0>;
  auto err = cudaFuncSetAttribute(
      fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (err != cudaSuccess) return err;
  fn<<<dim3((p.maxq + 31) / 32, p.hq, p.batch), 128, smem, s>>>(p);
  return cudaGetLastError();
}

#include "fixed_paged_launch.cuh"
