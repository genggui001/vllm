#pragma once

#include <cuda_runtime.h>

#include "flash.h"
#include "compact_prefill_layout.h"

namespace FLASH_NAMESPACE {

struct Flash_fwd_sm80_fp8_params : public Flash_fwd_params {
  const float* __restrict__ q_scale_ptr;
  const float* __restrict__ k_scale_ptr;
  const float* __restrict__ v_scale_ptr;
  bool packed_decode_gqa;
  bool packed_mtp_gqa;
  bool return_softmax_lse;
  void* split_padded_out;
  void* split_padded_lse;
  // Device query lengths, in this invocation's logical (possibly packed) rows.
  // Zero disables a bound. Filtered calls never enter the staging backend.
  int min_query_len;
  int max_query_len;
  // [B+1] exclusive page offsets followed by a ready flag at [B+1].
  // Null in every old invocation and in the complementary short GQA call.
  const int64_t* compact_page_prefix;
};

// Temporary Q/output layout: [physical_token * 2 + subhead, kv_head, 256].
// cu_seqlens_q is multiplied by two on device, including empty Graph rows.
struct Sm80MtpGqaPacking {
  const void* q;
  void* out;
  void* packed_q;
  const void* packed_out;
  const int* cu;
  int* packed_cu;
  const float* packed_lse;
  float* lse;
  int64_t tokens, heads, q_row_stride, q_head_stride;
  int64_t o_row_stride, o_head_stride;
  int batch;
  // Original physical query rows; long rows must not be read or overwritten.
  int max_query_len;
};

void run_sm80_mtp_gqa_packing(const Sm80MtpGqaPacking& args, bool unpack,
                              cudaStream_t stream);

void run_mha_fwd_sm80_fp8_split(Flash_fwd_sm80_fp8_params& params,
                                cudaStream_t stream);

void run_mha_fwd_sm80_fp8(Flash_fwd_sm80_fp8_params& params,
                          cudaStream_t stream);

void run_mha_fwd_sm80_fp8_staged(const Flash_fwd_sm80_fp8_params& params,
                                 void* q, void* k, void* v, int* block_table,
                                 int pages_per_sequence, cudaStream_t stream,
                                 bool prequantized_q = false);

void run_mha_fwd_sm80_fp8_prequantized_q(Flash_fwd_sm80_fp8_params& params,
                                         cudaStream_t stream);

void run_mha_fwd_sm80_fp8_compact(Flash_fwd_sm80_fp8_params& params,
                                  void* workspace,
                                  const Sm80CompactLayout& layout,
                                  int pages_per_sequence, int gather_blocks,
                                  cudaStream_t stream);

}  // namespace FLASH_NAMESPACE
