"""Per-layer MoBA examples. The caller has already written K into the pool."""

from itertools import accumulate

import torch
from sgl_kernel_npu.implementation.triton.attention.moba import (
    decode_boundaries,
    mapped_rows,
)
from sgl_kernel_npu.operators.attention import moba as ops


def eager_sparse(
    q,
    k_buffer,
    route_cache,
    *,
    positions,
    out_cache_loc,
    req_to_token,
    req_indices,
    seq_lens_cpu,
    req_rows,
    num_real,
    num_heads,
    page_size,
    softmax_scale,
    tp_group=None,
    block_size=4,
    restore_routes=False,
):
    """Packed prefill or one-token decode. Skip dummy requests and MLP padding."""
    slices = ops.moba_request_slices(seq_lens_cpu, req_rows, num_real=num_real)
    if not slices:
        return torch.zeros_like(q)
    device = q.device
    lengths = [n for _, _, _, n in slices]
    sizes = [b - a for _, a, b, _ in slices]
    cu = list(accumulate(sizes, initial=0))
    # In the common contiguous case avoid packing and unpacking query rows.
    active = None
    if slices[-1][2] != cu[-1]:
        active = torch.tensor(
            [j for _, a, b, _ in slices for j in range(a, b)], device=device
        )

    def pack(x):
        return x[: cu[-1]] if active is None else mapped_rows(x, active)

    pool_ids = req_indices[: len(slices)]
    if slices[-1][0] + 1 != len(slices):
        requests = torch.tensor([i for i, _, _, _ in slices], device=device)
        pool_ids = mapped_rows(req_indices, requests)
    pos = pack(positions)
    ops.update_moba_route_cache(
        k_buffer,
        route_cache,
        pos,
        pack(out_cache_loc),
        block_size=block_size,
    )
    pages = ops.build_moba_page_table(req_to_token, pool_ids, max(lengths))
    query = pack(q)
    pooled = ops.pool_moba_query(query, num_heads, tp_group)
    selections = q.new_empty((cu[-1], ops.MOBA_TOPK), dtype=torch.int32)
    for i, length in enumerate(lengths):
        # Last query is at length - 1. Only earlier full blocks are scored.
        width = (length - 1) // block_size
        route_ids = ops.moba_decode_route_ids(
            req_to_token,
            pool_ids[i : i + 1],
            max_blocks=width,
            block_size=block_size,
            num_route_blocks=k_buffer.numel() // k_buffer.size(-1) // block_size,
        ).flatten()
        if restore_routes:
            ops.rebuild_moba_route_keys(
                k_buffer, route_cache, route_ids, block_size=block_size
            )
        rows = slice(cu[i], cu[i + 1])
        ops.select_moba_blocks(
            pooled[rows],
            pos[rows],
            route_ids,
            route_cache,
            block_size=block_size,
            out=selections[rows],
        )
    result = ops.moba_block_sparse_attention(
        query,
        k_buffer,
        pages,
        torch.tensor(cu, device=device, dtype=torch.int64),
        torch.tensor(lengths, device=device, dtype=torch.int32),
        selections,
        num_kv_heads=1,
        page_size=page_size,
        block_size=block_size,
        max_seqlen_q=max(sizes),
        softmax_scale=softmax_scale,
    )
    if active is None and cu[-1] == q.size(0):
        return result
    out = q.new_zeros(q.shape)
    if active is None:
        out[: cu[-1]].copy_(result)
    else:
        mapped_rows(result, active, out)
    return out


def decode_tables(req_to_token, req_indices, *, context_length, k_buffer, block_size=4):
    """Build once per captured forward. All MoBA layers must share this slot map."""
    slots = k_buffer.numel() // k_buffer.size(-1)
    if context_length > req_to_token.size(1) or context_length > slots:
        raise ValueError("decode context exceeds table or KV capacity")
    routes = ops.moba_decode_route_ids(
        req_to_token,
        req_indices,
        max_blocks=(context_length - 1) // block_size,
        block_size=block_size,
        num_route_blocks=slots // block_size,
    )
    pages = ops.moba_decode_page_table(
        req_to_token,
        req_indices,
        max_pages=(context_length + 127) // 128,
        num_pages=slots // 128,
    )
    cu = decode_boundaries(req_indices)
    return routes, pages, cu


def decode_sparse(
    q,
    k_buffer,
    route_cache,
    *,
    tables,
    positions,
    out_cache_loc,
    seq_lens,
    num_heads,
    page_size,
    softmax_scale,
    tp_group=None,
    block_size=4,
):
    """Captured one-token decode. The caller discards padded output rows."""
    routes, pages, cu = tables
    ops.update_moba_route_cache_graph_safe(
        k_buffer,
        route_cache,
        positions,
        out_cache_loc,
        seq_lens,
        block_size=block_size,
        num_tokens=q.size(0),
    )
    ids = ops.select_moba_blocks_graph_safe(
        ops.pool_moba_query(q, num_heads, tp_group),
        positions,
        seq_lens,
        routes,
        route_cache,
        block_size=block_size,
    )
    return ops.moba_block_sparse_attention(
        q,
        k_buffer,
        pages,
        cu,
        seq_lens,
        ids,
        num_kv_heads=1,
        page_size=page_size,
        block_size=block_size,
        max_seqlen_q=1,
        softmax_scale=softmax_scale,
    )
