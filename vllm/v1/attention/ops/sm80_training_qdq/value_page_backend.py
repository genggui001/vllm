# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fixed-scale causal attention over existing 16-token FP8 KV pages."""

from importlib import import_module

import torch

from vllm.utils.math_utils import round_up
from vllm.v1.worker.workspace import current_workspace_manager

for extension in (
    "_vllm_sm80_fixed_value_sectors_writer_C",
    "_vllm_sm80_packed_decode_r169_C",
    "_vllm_sm80_packed_prefill_r166_C",
):
    import_module(f"vllm.vllm_flash_attn.{extension}")


def bounded_width(
    capacity, base_bytes, tokens, heads, table_width, budget=16 * 1024**2
):
    # Per 128-token tile, each query/head uses 128 scores and two reduction
    # factors. One extra factor stores the final denominator. Both buffers
    # start at a 256-byte boundary in the existing workspace.
    cell_bytes = tokens * heads * 4
    available = min(capacity - base_bytes, budget)
    tiles = min(
        262144 // 128,
        table_width * 16 // 128,
        (available - 510 - cell_bytes) // (130 * cell_bytes),
    )
    return 128 * tiles if tiles >= 16 else 0


def _whole_batch(layer, query, key_cache, value_cache, meta, output):
    tokens = meta.num_actual_tokens
    if not tokens:
        return output
    q = query[:tokens]
    dest = output[:tokens]
    heads = q.shape[1]
    direct = dest.is_contiguous()
    specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        ((heads, tokens), torch.float32)
    ]
    if not direct:
        specs.append((tuple(q.shape), q.dtype))

    manager = current_workspace_manager()
    batch = meta.seq_lens.numel()
    width = 0
    if 0 < meta.max_query_len <= 4 and 0 < batch <= 128 and tokens <= 512:
        reserved = round_up(heads * tokens * 4, 256)
        if not direct:
            reserved += round_up(q.numel() * q.element_size(), 256)
        budget = (128 if batch <= 8 else 1024) * 1024**2
        width = bounded_width(
            manager.current_capacity_bytes(),
            reserved,
            tokens,
            heads,
            meta.block_table.shape[1],
            budget,
        )
    if width:
        specs += [
            ((tokens, heads, width), torch.float32),
            ((tokens, heads, 2 * (width // 128) + 1), torch.float32),
        ]
    buffers = manager.get_simultaneous(*specs)
    target = dest if direct else buffers[1]
    args = (
        q,
        key_cache,
        value_cache,
        meta.query_start_loc,
        meta.seq_lens,
        meta.block_table,
        layer._q_scale,
        layer._k_scale,
        layer._v_scale,
        target,
        buffers[0],
        meta.max_query_len,
    )
    if width:
        torch.ops._vllm_sm80_packed_decode_r169_C.forward(*args, *buffers[-2:])
    else:
        torch.ops._vllm_sm80_packed_prefill_r166_C.forward(*args)
    if not direct:
        dest.copy_(target)
    return output


def write(layer, k, v, bank, slots):
    torch.ops._vllm_sm80_fixed_value_sectors_writer_C.write(
        k, v, bank, slots, layer._k_scale, layer._v_scale
    )


def forward(layer, query, key_cache, value_cache, meta, output):
    plan = getattr(meta, "sm80_prefix_plan", None)
    if plan is None or query.shape[1] != 8 or torch.cuda.is_current_stream_capturing():
        return _whole_batch(layer, query, key_cache, value_cache, meta, output)
    from types import SimpleNamespace

    boundary, cut, left_max, right_max = plan
    tokens = meta.num_actual_tokens
    for rows, starts, queries, maxq in (
        (
            slice(None, boundary),
            meta.query_start_loc[: boundary + 1],
            slice(0, cut),
            left_max,
        ),
        (
            slice(boundary, None),
            meta.query_start_loc[boundary:] - cut,
            slice(cut, tokens),
            right_max,
        ),
    ):
        sub = SimpleNamespace(
            seq_lens=meta.seq_lens[rows],
            query_start_loc=starts,
            block_table=meta.block_table[rows],
            max_query_len=maxq,
            num_actual_tokens=queries.stop - queries.start,
        )
        _whole_batch(
            layer, query[queries], key_cache, value_cache, sub, output[queries]
        )
    return output
