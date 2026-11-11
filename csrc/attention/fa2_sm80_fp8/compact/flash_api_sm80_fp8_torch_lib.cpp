#include "namespace_config.h"

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include <vector>

#include "registration.h"

using torch::stable::Tensor;

namespace FLASH_NAMESPACE {

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_group32_mixed_compact(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    int64_t max_decode_seqlen_k, double softmax_scale, bool is_causal,
    int64_t num_splits, int64_t stage_budget_bytes, Tensor workspace);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    double softmax_scale, bool is_causal);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_lse(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    double softmax_scale, bool is_causal);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_prequantized_q(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    double softmax_scale, bool is_causal);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_lse_prequantized_q(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    double softmax_scale, bool is_causal);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_group32_mixed(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    int64_t max_decode_seqlen_k, double softmax_scale, bool is_causal,
    int64_t num_splits);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_group32(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    double softmax_scale, bool is_causal, int64_t num_splits);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_group32_lse(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    double softmax_scale, bool is_causal, int64_t num_splits);

std::vector<Tensor> mha_varlen_fwd_sm80_fp8_group32_prefill_workspace_lse(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
    const Tensor& cu_seqlens_q, const Tensor& seqused_k,
    const Tensor& block_table, const Tensor& q_scale, const Tensor& k_scale,
    const Tensor& v_scale, int64_t max_seqlen_q, int64_t max_seqlen_k,
    double softmax_scale, bool is_causal, int64_t stage_budget_bytes,
    Tensor workspace);

}  // namespace FLASH_NAMESPACE

STABLE_TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "varlen_fwd_group32_mixed_compact(Tensor q, Tensor k, Tensor v, Tensor! "
      "out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, int max_decode_seqlen_k, float softmax_scale, "
      "bool is_causal, int num_splits, int stage_budget_bytes, Tensor! "
      "workspace) -> Tensor[]");
  ops.def(
      "varlen_fwd_group32_mixed(Tensor q, Tensor k, Tensor v, Tensor! out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, int max_decode_seqlen_k, float softmax_scale, "
      "bool is_causal, int num_splits=0) -> Tensor[]");
  ops.def(
      "varlen_fwd_group32_prefill_workspace_lse(Tensor q, Tensor k, Tensor v, "
      "Tensor! out, Tensor cu_seqlens_q, Tensor seqused_k, "
      "Tensor block_table, Tensor q_scale, Tensor k_scale, Tensor v_scale, "
      "int max_seqlen_q, int max_seqlen_k, float softmax_scale, "
      "bool is_causal, int stage_budget_bytes, Tensor! workspace) -> Tensor[]");
  ops.def(
      "varlen_fwd_group32(Tensor q, Tensor k, Tensor v, Tensor! out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, float softmax_scale, bool is_causal, "
      "int num_splits=0) -> Tensor[]");
  ops.def(
      "varlen_fwd_group32_lse(Tensor q, Tensor k, Tensor v, Tensor! out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, float softmax_scale, bool is_causal, "
      "int num_splits=0) -> Tensor[]");
  ops.def(
      "varlen_fwd(Tensor q, Tensor k, Tensor v, Tensor! out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, float softmax_scale, bool is_causal) -> Tensor[]");
  ops.def(
      "varlen_fwd_prequantized_q(Tensor q, Tensor k, Tensor v, Tensor! out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, float softmax_scale, bool is_causal) -> Tensor[]");
  ops.def(
      "varlen_fwd_lse(Tensor q, Tensor k, Tensor v, Tensor! out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, float softmax_scale, bool is_causal) -> Tensor[]");
  ops.def(
      "varlen_fwd_lse_prequantized_q(Tensor q, Tensor k, Tensor v, Tensor! "
      "out, "
      "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, "
      "Tensor q_scale, Tensor k_scale, Tensor v_scale, int max_seqlen_q, "
      "int max_seqlen_k, float softmax_scale, bool is_causal) -> Tensor[]");
}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
  ops.impl(
      "varlen_fwd_group32_mixed_compact",
      TORCH_BOX(
          &FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8_group32_mixed_compact));
  ops.impl("varlen_fwd_group32_mixed",
           TORCH_BOX(&FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8_group32_mixed));
  ops.impl(
      "varlen_fwd_group32_prefill_workspace_lse",
      TORCH_BOX(&FLASH_NAMESPACE::
                    mha_varlen_fwd_sm80_fp8_group32_prefill_workspace_lse));
  ops.impl("varlen_fwd_group32",
           TORCH_BOX(&FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8_group32));
  ops.impl("varlen_fwd_group32_lse",
           TORCH_BOX(&FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8_group32_lse));
  ops.impl("varlen_fwd", TORCH_BOX(&FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8));
  ops.impl("varlen_fwd_prequantized_q",
           TORCH_BOX(&FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8_prequantized_q));
  ops.impl("varlen_fwd_lse",
           TORCH_BOX(&FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8_lse));
  ops.impl(
      "varlen_fwd_lse_prequantized_q",
      TORCH_BOX(&FLASH_NAMESPACE::mha_varlen_fwd_sm80_fp8_lse_prequantized_q));
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
