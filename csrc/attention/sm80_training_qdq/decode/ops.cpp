#include <ATen/ATen.h>
#include <torch/library.h>
#include "core/registration.h"
namespace vllm::energon_decode_r169_tp8_r93_wide {
void paged_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu,
                   at::Tensor lens, at::Tensor table, at::Tensor qs,
                   at::Tensor ks, at::Tensor vs, at::Tensor out, at::Tensor lse,
                   int64_t mq, int64_t limit);
}
namespace vllm::energon_decode_r169_tp8_r93 {
void paged_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu,
                   at::Tensor lens, at::Tensor table, at::Tensor qs,
                   at::Tensor ks, at::Tensor vs, at::Tensor out, at::Tensor lse,
                   int64_t mq, at::Tensor scores, at::Tensor factors);
}
static void fixed_paged_forward(at::Tensor q, at::Tensor k, at::Tensor v,
                                at::Tensor cu, at::Tensor lens,
                                at::Tensor table, at::Tensor qs, at::Tensor ks,
                                at::Tensor vs, at::Tensor out, at::Tensor lse,
                                int64_t mq, at::Tensor scores,
                                at::Tensor factors) {
  TORCH_CHECK(k.dim() == 4 && k.size(1) == 16 && lens.numel() > 0 && mq > 0 &&
              mq <= 64 * 65535);
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 8 && k.size(2) == 1 &&
              out.is_contiguous());
  vllm::energon_decode_r169_tp8_r93::paged_forward(
      q, k, v, cu, lens, table, qs, ks, vs, out, lse, mq, scores, factors);
  if (scores.size(2) < table.size(1) * 16) {
    vllm::energon_decode_r169_tp8_r93_wide::paged_forward(
        q, k, v, cu, lens, table, qs, ks, vs, out, lse, mq, scores.size(2));
  }
}
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
  m.def(
      "forward(Tensor q, Tensor k, Tensor v, Tensor cu, Tensor lengths, Tensor "
      "table, Tensor qs, Tensor ks, Tensor vs, Tensor(a!) out, Tensor(b!) lse, "
      "int max_q, Tensor(c!) scores, Tensor(d!) factors) -> ()");
}
TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, m) {
  m.impl("forward", &fixed_paged_forward);
}
REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
