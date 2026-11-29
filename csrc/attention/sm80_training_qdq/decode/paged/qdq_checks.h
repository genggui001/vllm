// Copyright (c) 2026. All rights reserved.
#pragma once
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

inline void check_tensor_qdq256(const at::Tensor& x, const at::Tensor& q,
                                at::ScalarType dtype, const char* name) {
  TORCH_CHECK(x.is_cuda() && x.device() == q.device() &&
                  x.scalar_type() == dtype && x.is_contiguous(),
              name,
              " must be contiguous on the Q device with the expected dtype");
}

inline void check_qdq256_inputs(const at::Tensor& q, const at::Tensor& k,
                                const at::Tensor& v, const at::Tensor& qs,
                                const at::Tensor& ks, const at::Tensor& vs,
                                const std::optional<at::Tensor>& cq,
                                const std::optional<at::Tensor>& ck, int batch,
                                int maxq, int maxk, double scale) {
  check_tensor_qdq256(q, q, at::kBFloat16, "Q");
  check_tensor_qdq256(k, q, at::kBFloat16, "K");
  check_tensor_qdq256(v, q, at::kBFloat16, "V");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.sizes() == k.sizes() &&
                  q.size(2) == 256 && k.size(2) == 256 && q.size(1) > 0 &&
                  k.size(1) > 0 && q.size(1) % k.size(1) == 0,
              "Expected flattened BF16 QKV with D=256 and valid GQA heads");
  const auto* props = at::cuda::getDeviceProperties(q.get_device());
  TORCH_CHECK(props->major == 8 && props->minor == 0,
              "QDQ CUDA kernels require SM80");
  for (const auto& s : {qs, ks, vs}) {
    check_tensor_qdq256(s, q, at::kFloat, "scale");
    TORCH_CHECK(s.numel() == 1, "Expected scalar descales");
  }
  TORCH_CHECK(
      batch > 0 && maxq >= 0 && maxk >= 0 && std::isfinite(scale) && scale > 0,
      "Invalid sequence dimensions or softmax scale");
  TORCH_CHECK(cq.has_value() == ck.has_value(),
              "Both cumulative lengths are required");
  if (cq.has_value()) {
    for (const auto& cu : {*cq, *ck}) {
      check_tensor_qdq256(cu, q, at::kInt, "cu_seqlens");
      TORCH_CHECK(cu.dim() == 1 && cu.numel() == batch + 1,
                  "Invalid cumulative length shape");
    }
  } else {
    TORCH_CHECK(q.size(0) == int64_t(batch) * maxq &&
                    k.size(0) == int64_t(batch) * maxk,
                "Invalid dense sequence shape");
  }
  // Scale values and cumulative-length values are checked on-device by the
  // caller's quantization kernel, before this private entry point is launched.
}

inline void check_stats_qdq256(const at::Tensor& q, const at::Tensor& lse,
                               const at::Tensor& hist, int maxk,
                               int logical_n) {
  check_tensor_qdq256(lse, q, at::kFloat, "LSE");
  check_tensor_qdq256(hist, q, at::kFloat, "history");
  TORCH_CHECK(lse.numel() == q.size(0) * q.size(1), "Invalid LSE size");
  TORCH_CHECK(hist.numel() == int64_t((maxk + logical_n - 1) / logical_n) *
                                  q.size(0) * q.size(1),
              "Invalid maximum history size");
}
