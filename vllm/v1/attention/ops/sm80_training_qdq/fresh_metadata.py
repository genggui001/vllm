# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def value_page_short_plan(common, meta):
    """Use a live, unpadded CPU schedule produced for these same device tensors."""
    if common.causal is not True or common.max_query_len < 128:
        return None
    source = getattr(common, "sm80_prefix_source", None)
    if (
        source is None
        or source[0] is not common.query_start_loc
        or source[1] is not common.seq_lens
    ):
        return None
    starts = common.query_start_loc_cpu
    upper = common.seq_lens_cpu_upper_bound
    prompt = source[2]
    batch = common.num_reqs
    if any(
        t is None or t.device.type != "cpu" or t.ndim != 1
        for t in (starts, upper, prompt)
    ):
        return None
    if starts.numel() != batch + 1 or upper.numel() != batch or prompt.numel() != batch:
        return None
    offsets = starts.tolist()
    q = [b - a for a, b in zip(offsets, offsets[1:])]
    if (
        not q
        or offsets[0]
        or offsets[-1] != meta.num_actual_tokens
        or min(q) <= 0
        or max(q) != common.max_query_len
    ):
        return None
    boundary = next(i for i, count in enumerate(q) if count > 4)
    if not 3 <= boundary <= 128 or offsets[boundary] > 512:
        return None
    # Long contexts in the prefix motivated the measured split. Each kernel
    # dispatches on the actual device lengths and consumes the original KV pages.
    if (
        max(
            min(a, b)
            for a, b in zip(upper[:boundary].tolist(), prompt[:boundary].tolist())
        )
        < 6912
    ):
        return None
    return boundary, offsets[boundary], max(q[:boundary]), max(q[boundary:])
