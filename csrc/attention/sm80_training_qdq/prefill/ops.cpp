#include <ATen/ATen.h>
#include <torch/library.h>
#include "core/registration.h"
namespace vllm::energon_prefill_r166_prefill_training_tp8_prefill {
void paged_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu,
                   at::Tensor lens, at::Tensor table, at::Tensor qs,
                   at::Tensor ks, at::Tensor vs, at::Tensor out, at::Tensor lse,
                   int64_t mq);
}
static void fixed_paged_forward(at::Tensor q, at::Tensor k, at::Tensor v,
                                at::Tensor cu, at::Tensor lens,
                                at::Tensor table, at::Tensor qs, at::Tensor ks,
                                at::Tensor vs, at::Tensor out, at::Tensor lse,
                                int64_t mq) {
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 8 && k.size(2) == 1);
  TORCH_CHECK(k.dim() == 4 && k.size(1) == 16 && lens.numel() > 0 && mq > 0 &&
              mq <= 64 * 65535);
  vllm::energon_prefill_r166_prefill_training_tp8_prefill::paged_forward(
      q, k, v, cu, lens, table, qs, ks, vs, out, lse, mq);
}
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
  m.def(
      "forward(Tensor q, Tensor k, Tensor v, Tensor cu, Tensor lengths, Tensor "
      "table, Tensor qs, Tensor ks, Tensor vs, Tensor(a!) out, Tensor(b!) lse, "
      "int max_q) -> ()");
}
TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, m) {
  m.impl("forward", &fixed_paged_forward);
}
REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
