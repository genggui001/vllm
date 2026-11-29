#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Like FlashAttention's Flash_{fwd,bwd}_params: lengths are launch data,
// never C++ template arguments. Address products use 64-bit arithmetic.
struct QdqCudaParams {
  const void *q, *k, *v, *dout;
  void *out, *dq, *dk, *dv;
  const float *qs, *ks, *vs, *slopes;
  float *out32, *lse, *history, *delta, *metadata, *dkp, *dvp;
  const int *cq, *ck;
  const int64_t* seed;
  int tq, tk, batch, hq, hk, d, maxq, maxk, ln;
  int wl, wr, slope_batch;
  float scale, dropout, softcap;
  bool causal;
};
cudaError_t qdq_quantize(const QdqCudaParams&, const void*, const void*,
                         const void*, bool*, cudaStream_t);
cudaError_t qdq_delta(const QdqCudaParams&, cudaStream_t);
cudaError_t qdq_reduce(const QdqCudaParams&, cudaStream_t);
cudaError_t qdq_dq(const QdqCudaParams&, cudaStream_t);
cudaError_t qdq_dkv(const QdqCudaParams&, cudaStream_t, int sm_count);
cudaError_t qdq_fwd(const QdqCudaParams&, cudaStream_t);
