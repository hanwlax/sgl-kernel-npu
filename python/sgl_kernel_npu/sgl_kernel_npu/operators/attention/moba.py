# SPDX-License-Identifier: Apache-2.0
"""Shared-KV MoBA routing and paged block-sparse attention.

Adapted from the supplied flash_moba_reference. Physical route IDs address
cache rows, while the selection passed to attention contains logical IDs.
"""

from __future__ import annotations

from functools import partial

import torch

from ...implementation.cce import HAS_MOBA_ROUTING, HAS_ROW_TRANSFER
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

MOBA_BLOCK_SIZE = 4
MOBA_TOPK = 512
GBSA_PAGE_SIZE = 128
_ROUTE_CHUNK_BLOCKS = 8192
_FLOATS = (torch.bfloat16, torch.float16, torch.float32)


def _check_indices(device, *indices):
    for x in indices:
        if x.device != device or x.dtype not in (torch.int32, torch.int64):
            raise ValueError("MoBA indices must be int32/int64 on the cache device")


def _key_rows(k_buffer, num_kv_heads, head_dim):
    if num_kv_heads != 1 or head_dim <= 0:
        raise ValueError("MoBA requires one shared KV head with positive head_dim")
    if k_buffer.dtype not in _FLOATS or not k_buffer.is_contiguous():
        raise ValueError("MoBA needs contiguous FP16/BF16/FP32 KV storage")
    if (
        k_buffer.ndim not in (2, 3, 4)
        or k_buffer.size(-1) != head_dim
        or (k_buffer.ndim > 2 and k_buffer.size(-2) != 1)
    ):
        raise ValueError("expected [slots,D], [slots,1,D] or [pages,size,1,D]")
    return k_buffer.view(-1, head_dim)


def moba_num_route_blocks(k_buffer, *, num_kv_heads, head_dim, block_size):
    """Count physical blocks, including a possible incomplete last block."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    slots = _key_rows(k_buffer, num_kv_heads, head_dim).size(0)
    return (slots + block_size - 1) // block_size


def ensure_moba_route_cache(
    route_cache, k_buffer, *, num_kv_heads, head_dim, block_size, scratch_rows=1
):
    """Allocate before capture. Preserve keys on same-device growth or cast."""
    blocks = moba_num_route_blocks(
        k_buffer, num_kv_heads=num_kv_heads, head_dim=head_dim, block_size=block_size
    )
    rows = blocks + max(1, int(scratch_rows))
    compatible = (
        route_cache is not None
        and route_cache.ndim == 2
        and route_cache.size(1) == head_dim
        and route_cache.device == k_buffer.device
    )
    if (
        compatible
        and route_cache.size(0) >= rows
        and route_cache.dtype == k_buffer.dtype
        and route_cache.is_contiguous()
    ):
        return route_cache
    result = k_buffer.new_empty(rows, head_dim)
    if compatible:
        n = min(rows, route_cache.size(0))
        result[:n].copy_(route_cache[:n])
    return result


def moba_kv_cache_pages(k_buffer, *, page_size, num_kv_heads, head_dim):
    """Zero-copy view. Pass 128 for the physical GBSA page width."""
    rows = _key_rows(k_buffer, num_kv_heads, head_dim)
    if page_size <= 0 or page_size % GBSA_PAGE_SIZE or rows.size(0) % page_size:
        raise ValueError(
            "MoBA requires full pages with a positive multiple of 128 tokens"
        )
    return rows.view(-1, page_size, num_kv_heads, head_dim)


def reorder_moba_query(query, num_heads, *, main_dim=192, tail_dim=64):
    """Unpack [T, all main | all tail] into [T, H, main+tail] before TP."""
    if (
        query.ndim != 2
        or min(num_heads, main_dim, tail_dim) <= 0
        or query.size(1) != num_heads * (main_dim + tail_dim)
    ):
        raise ValueError("invalid packed query shape")
    return _kernels().reorder(query, num_heads, main_dim, tail_dim)


def pool_moba_query(q, num_heads, group=None):
    """FP32 global head average for TP-sharded [tokens, local_heads, D]."""
    size = 1 if group is None else group.world_size
    if q.ndim != 3 or num_heads <= 0 or q.size(1) * size != num_heads:
        raise ValueError("num_heads must be the total number of query heads")
    if size == 1:
        return _kernels().pool(q, num_heads)
    summed = group.all_reduce(_kernels().pool(q, 1))
    return _kernels().pool(summed.unsqueeze(1), num_heads)


def gather_moe_row_shards(shard_out, num_tokens, rank, group):
    """Sum disjoint, zero-padded token shards after EP all-to-all."""
    chunk, size = shard_out.size(0), group.world_size
    if not (0 <= rank < size and 0 <= num_tokens <= chunk * size):
        raise ValueError("invalid rank or token count for equal row shards")
    if size == 1:
        return shard_out[:num_tokens]
    start = rank * chunk
    valid = min(chunk, max(0, num_tokens - start))
    if HAS_ROW_TRANSFER:
        from ...implementation.cce.data_move.row_transfer import shard
    else:
        from ...implementation.triton.attention.moba import shard

    full = shard(shard_out, start, valid, size)
    return group.all_reduce(full)[:num_tokens]


def _moba_gather_req_table_columns(req_to_token, req_indices, columns):
    """Fixed-shape gather. Clamp dummy rows and columns before addressing."""
    _check_indices(req_to_token.device, req_to_token, req_indices, columns)
    if (
        req_to_token.ndim != 2
        or not req_to_token.numel()
        or req_indices.ndim != 1
        or columns.ndim != 1
    ):
        raise ValueError(
            "expected nonempty request table and 1D row and column indices"
        )
    return _kernels().table(
        req_to_token, req_indices, columns.numel(), 1, None, columns.contiguous()
    )


def _table(req_to_token, req_indices, width, stride, capacity):
    if stride <= 0:
        raise ValueError("block_size must be positive")
    if width <= 0 or not req_indices.numel():
        return req_to_token.new_empty(
            (req_indices.numel(), max(width, 0)), dtype=torch.int32
        )
    if capacity is not None and capacity <= 0:
        raise ValueError("nonempty MoBA table requires positive physical capacity")
    _check_indices(req_to_token.device, req_indices, req_to_token)
    if req_to_token.ndim != 2 or not req_to_token.numel() or req_indices.ndim != 1:
        raise ValueError(
            "expected nonempty [requests, tokens] table and 1D request IDs"
        )
    return _kernels().table(req_to_token, req_indices, width, stride, capacity)


def build_moba_page_table(
    req_to_token, req_indices, max_seq_len, *, page_size=GBSA_PAGE_SIZE
):
    """Eager logical to physical page mapping, always in 128-token units."""
    if page_size != GBSA_PAGE_SIZE:
        raise ValueError("build_moba_page_table expects page_size=128")
    if max_seq_len > req_to_token.size(1):
        raise ValueError("max_seq_len exceeds request table width")
    return _table(
        req_to_token,
        req_indices,
        (max_seq_len + page_size - 1) // page_size,
        page_size,
        None,
    )


def moba_decode_route_ids(
    req_to_token,
    req_indices,
    *,
    max_blocks,
    block_size=MOBA_BLOCK_SIZE,
    num_route_blocks,
):
    """Fixed-width [rows,max_blocks] route IDs, excluding scratch rows."""
    return _table(req_to_token, req_indices, max_blocks, block_size, num_route_blocks)


def moba_decode_page_table(req_to_token, req_indices, *, max_pages, num_pages):
    """Fixed-width [rows,max_pages] physical kernel pages for decode."""
    return _table(req_to_token, req_indices, max_pages, GBSA_PAGE_SIZE, num_pages)


def moba_request_slices(seq_lens, req_rows, *, num_real):
    """CPU metadata to active (request, begin, end, kv_length) tuples."""
    result = []
    cursor = 0
    for i, (length, rows) in enumerate(zip(seq_lens, req_rows)):
        if cursor >= num_real:
            break
        end = min(cursor + max(0, int(rows)), num_real)
        if int(length) > 0 and end > cursor:
            result.append((i, cursor, end, int(length)))
        cursor = end
    return result


def _kernels(use_cce=HAS_MOBA_ROUTING):
    if use_cce:
        from ...implementation.cce.attention import moba
    else:
        from ...implementation.triton.attention import moba

    return moba


def _route_storage(k_buffer, route_cache, block_size):
    if (
        block_size <= 0
        or route_cache.ndim != 2
        or not route_cache.is_contiguous()
        or route_cache.dtype != k_buffer.dtype
        or route_cache.device != k_buffer.device
    ):
        raise ValueError(
            "expected positive block_size and matching contiguous [blocks,D] cache"
        )
    return _key_rows(k_buffer, 1, route_cache.size(1))


def _prefix(keys, positions, slots, lengths, num_tokens):
    n = positions.numel() if num_tokens is None else num_tokens
    for x in (positions, slots, lengths):
        if x is not None:
            _check_indices(keys.device, x)
            if x.ndim != 1 or x.numel() < n:
                raise ValueError("each metadata vector must cover num_tokens")
    return n


def _refresh(
    k_buffer,
    route_cache,
    positions,
    out_cache_loc,
    seq_lens=None,
    *,
    block_size=MOBA_BLOCK_SIZE,
    num_tokens=None,
    graph,
    use_cce=HAS_MOBA_ROUTING,
):
    if route_cache is None or (num_tokens is not None and num_tokens <= 0):
        return
    keys = _route_storage(k_buffer, route_cache, block_size)
    n = _prefix(keys, positions, out_cache_loc, seq_lens, num_tokens)
    if not n:
        return
    pos, slots = positions[:n], out_cache_loc[:n]
    blocks = (keys.size(0) + block_size - 1) // block_size
    if graph:
        if keys.size(0) < block_size or route_cache.size(0) <= blocks:
            return
        lengths = None if seq_lens is None else seq_lens[:n]
        _kernels(use_cce).route_mean(
            keys, route_cache, slots, block_size, pos, lengths, graph=True
        )
        return
    _kernels(use_cce).validate(pos, slots, keys.size(0), block_size)
    if route_cache.size(0) < blocks:
        raise ValueError("route_cache does not cover the physical KV pool")
    _kernels(use_cce).route_mean(keys, route_cache, slots, block_size, pos)


def _rebuild(
    k_buffer,
    route_cache,
    route_ids,
    *,
    block_size=MOBA_BLOCK_SIZE,
    use_cce=HAS_MOBA_ROUTING,
):
    keys = _route_storage(k_buffer, route_cache, block_size)
    _check_indices(keys.device, route_ids)
    if route_ids.ndim != 1 or route_cache.size(0) < keys.size(0) // block_size:
        raise ValueError(
            "expected 1D route_ids and a cache covering all complete blocks"
        )
    if not route_ids.numel():
        return
    for ids in route_ids.split(_ROUTE_CHUNK_BLOCKS):
        _kernels(use_cce).route_mean(keys, route_cache, ids, block_size)


_UPDATE = "attention.update_moba_route_cache"
_GRAPH_UPDATE = "attention.update_moba_route_cache_graph_safe"
_REBUILD = "attention.rebuild_moba_route_keys"


@register_operator(_UPDATE)
def update_moba_route_cache(
    k_buffer,
    route_cache,
    positions,
    out_cache_loc,
    *,
    block_size=MOBA_BLOCK_SIZE,
    num_tokens=None,
    impl="auto",
):
    """Eager. Validate completed physical blocks and write their FP32 means in place."""
    return get_impl_by_name(_UPDATE, impl)(
        k_buffer,
        route_cache,
        positions,
        out_cache_loc,
        block_size=block_size,
        num_tokens=num_tokens,
    )


@register_operator(_GRAPH_UPDATE)
def update_moba_route_cache_graph_safe(
    k_buffer,
    route_cache,
    positions,
    out_cache_loc,
    seq_lens=None,
    *,
    block_size=MOBA_BLOCK_SIZE,
    num_tokens=None,
    impl="auto",
):
    """Decode. Skip incomplete, invalid and dummy slots without synchronizing."""
    return get_impl_by_name(_GRAPH_UPDATE, impl)(
        k_buffer,
        route_cache,
        positions,
        out_cache_loc,
        seq_lens,
        block_size=block_size,
        num_tokens=num_tokens,
    )


@register_operator(_REBUILD)
def rebuild_moba_route_keys(
    k_buffer, route_cache, route_ids, *, block_size=MOBA_BLOCK_SIZE, impl="auto"
):
    """PD receive. Restore keys for distinct, valid, full physical blocks."""
    return get_impl_by_name(_REBUILD, impl)(
        k_buffer, route_cache, route_ids, block_size=block_size
    )


def _selection(q, positions, ids, cache, block_size, topk, out=None):
    _check_indices(cache.device, positions, ids)
    if (
        block_size <= 0
        or topk < 1
        or q.ndim != 2
        or positions.ndim != 1
        or positions.numel() < q.size(0)
        or cache.ndim != 2
        or q.size(1) != cache.size(1)
        or not q.size(1)
        or not cache.is_contiguous()
        or cache.dtype not in _FLOATS
        or q.device != cache.device
        or q.dtype not in _FLOATS
    ):
        raise ValueError(
            "invalid MoBA queries, positions, route cache, block size or topk"
        )
    if out is None:
        return q.new_empty((q.size(0), topk), dtype=torch.int32)
    if (
        out.device != q.device
        or out.shape != (q.size(0), topk)
        or out.dtype != torch.int32
        or not out.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous int32 [rows,topk] output on the query device"
        )
    return out


def select_moba_blocks(
    q_pooled,
    positions,
    route_ids,
    route_cache,
    *,
    block_size=MOBA_BLOCK_SIZE,
    topk=MOBA_TOPK,
    out=None,
):
    """Eager one-request selection. Column zero is current, padding is -1."""
    out = _selection(q_pooled, positions, route_ids, route_cache, block_size, topk, out)
    if route_ids.ndim != 1:
        raise ValueError(
            "expected a 1D route table covering all earlier logical blocks"
        )
    return _kernels().select(
        q_pooled,
        positions,
        None,
        route_ids,
        route_cache,
        block_size,
        topk,
        route_ids.numel(),
        out,
    )


_GRAPH_SELECT = "attention.select_moba_blocks_graph_safe"


def _select_decode(
    q_pooled,
    positions,
    seq_lens,
    route_ids,
    route_cache,
    *,
    block_size=MOBA_BLOCK_SIZE,
    topk=MOBA_TOPK,
    max_blocks=None,
    use_cce=HAS_MOBA_ROUTING,
):
    out = _selection(q_pooled, positions, route_ids, route_cache, block_size, topk)
    _check_indices(route_cache.device, seq_lens)
    if (
        seq_lens.shape != (q_pooled.size(0),)
        or route_ids.ndim != 2
        or route_ids.size(0) != q_pooled.size(0)
    ):
        raise ValueError("decode requires one length and route table row per query")
    width = route_ids.size(1) if max_blocks is None else max_blocks
    if width < 0 or width > route_ids.size(1):
        raise ValueError("max_blocks must fit in the decode route table")
    return _kernels(use_cce).select(
        q_pooled,
        positions,
        seq_lens,
        route_ids,
        route_cache,
        block_size,
        topk,
        width,
        out,
    )


@register_operator(_GRAPH_SELECT)
def select_moba_blocks_graph_safe(
    q_pooled,
    positions,
    seq_lens,
    route_ids,
    route_cache,
    *,
    block_size=MOBA_BLOCK_SIZE,
    topk=MOBA_TOPK,
    max_blocks=None,
    impl="auto",
):
    """Decode [rows,D] queries against [rows,max_blocks] IDs. Dummy rows select only 0."""
    return get_impl_by_name(_GRAPH_SELECT, impl)(
        q_pooled,
        positions,
        seq_lens,
        route_ids,
        route_cache,
        block_size=block_size,
        topk=topk,
        max_blocks=max_blocks,
    )


for _name, _fn in (
    (_UPDATE, partial(_refresh, graph=False)),
    (_GRAPH_UPDATE, partial(_refresh, graph=True)),
    (_REBUILD, _rebuild),
    (_GRAPH_SELECT, _select_decode),
):
    register_impl(_name, "auto")(_fn)
    register_impl(_name, "triton")(partial(_fn, use_cce=False))
    if HAS_MOBA_ROUTING:
        register_impl(_name, "cce")(_fn)


_BLOCK_SELECT = "attention.moba_block_select"


@register_impl(_BLOCK_SELECT, "auto", supported_generations=[Generation.ARCH35])
@register_impl(_BLOCK_SELECT, "cce", supported_generations=[Generation.ARCH35])
def _block_select(q_pooled, positions, pages, seq_lens, route_cache, cu_seqlens_q):
    if not hasattr(torch.ops.npu, "cce_moba_block_select"):
        raise RuntimeError("Rebuild the wheel with cce_moba_block_select")
    return torch.ops.npu.cce_moba_block_select(
        q_pooled, positions, pages, seq_lens, route_cache, cu_seqlens_q
    )


@register_operator(_BLOCK_SELECT)
def moba_block_select(
    q_pooled, positions, pages, seq_lens, route_cache, *, cu_seqlens_q=None, impl="auto"
):
    """Return GBSA-ready ascending logical IDs [1,T,512] and counts [1,T].

    Pages are physical 128-token pages. Pass packed query boundaries for
    prefill, omit for one query per request. The current block is mandatory.
    Equal FP32 scores prefer the earlier logical block.
    """
    return get_impl_by_name(_BLOCK_SELECT, impl)(
        q_pooled, positions, pages, seq_lens, route_cache, cu_seqlens_q
    )


_ATTN = "attention.moba_block_sparse_attention"


def _attention(
    q,
    k_buffer,
    pages,
    cu_seqlens_q,
    seq_lens,
    block_ids,
    *,
    num_kv_heads,
    page_size,
    block_size,
    max_seqlen_q,
    softmax_scale,
):
    from sgl_kernel_npu.operators import attention

    if q.ndim != 3 or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("MoBA requires FP16/BF16 [T,H,D] queries")
    if k_buffer.dtype != q.dtype or k_buffer.device != q.device:
        raise ValueError("MoBA requires query and KV devices and dtypes to match")
    if (
        page_size <= 0
        or block_size <= 0
        or page_size % GBSA_PAGE_SIZE
        or page_size % block_size
    ):
        raise ValueError("page_size must be a positive multiple of 128 and block_size")
    kv = moba_kv_cache_pages(
        k_buffer,
        page_size=GBSA_PAGE_SIZE,
        num_kv_heads=num_kv_heads,
        head_dim=q.size(2),
    )
    _check_indices(q.device, pages, cu_seqlens_q, seq_lens)
    selected = isinstance(block_ids, tuple)
    if selected:
        ids, counts = block_ids
        _check_indices(q.device, ids, counts)
        if (
            block_size != MOBA_BLOCK_SIZE
            or ids.shape != (1, q.size(0), MOBA_TOPK)
            or counts.shape != (1, q.size(0))
            or ids.dtype != torch.int32
            or counts.dtype != torch.int32
            or not ids.is_contiguous()
            or not counts.is_contiguous()
        ):
            raise ValueError("expected moba_block_select outputs and block_size=4")
    else:
        _check_indices(q.device, block_ids)
        if block_ids.dtype != torch.int32 or block_ids.shape != (q.size(0), MOBA_TOPK):
            raise ValueError("block_ids must be int32 [T,512]")
    if (
        pages.ndim != 2
        or pages.size(1) > kv.size(0)
        or pages.dtype != torch.int32
        or cu_seqlens_q.shape != (pages.size(0) + 1,)
        or cu_seqlens_q.dtype != torch.int64
        or seq_lens.shape != (pages.size(0),)
        or seq_lens.dtype != torch.int32
    ):
        raise ValueError(
            "expected int32 [B,pages] within KV capacity, int64 [B+1] boundaries and int32 [B] lengths"
        )
    if not q.size(0):
        return torch.empty_like(q)
    if not pages.numel() or max_seqlen_q < 1:
        raise ValueError("nonempty queries require pages and a positive max_seqlen_q")
    impl = "auto"
    if not selected:
        ids, counts = attention.qsa_sort_count_groups(block_ids.contiguous(), impl=impl)
    shape = [1, block_size]
    options = {
        "cu_seqlens_q": cu_seqlens_q.contiguous(),
        "seqused_kv": _kernels().positive(seq_lens),
        "layout_q": "TND",
        "layout_kv": "PA_BBND",
        "layout_sparse_pattern": 4,
        "mask_mode": 1,
        "residual_block_mode": 0,
        "is_consistent_topk": False,
        "softmax_precision": 0,
    }
    schedule = attention.generic_block_sparse_attention_metadata(
        ids,
        counts,
        q.size(1),
        num_kv_heads,
        q.size(2),
        shape,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=pages.size(1) * GBSA_PAGE_SIZE,
        **options,
    )
    out, _ = attention.generic_block_sparse_attention(
        q.contiguous(),
        kv,
        kv,
        ids,
        counts,
        shape,
        metadata=schedule,
        block_table=pages.contiguous(),
        softmax_scale=softmax_scale,
        impl=impl,
        **options,
    )
    return out


register_impl(_ATTN, "auto")(_attention)
register_impl(_ATTN, "cann_ops_transformer")(_attention)


@register_operator(_ATTN)
def moba_block_sparse_attention(
    q,
    k_buffer,
    pages,
    cu_seqlens_q,
    seq_lens,
    block_ids,
    *,
    num_kv_heads,
    page_size,
    block_size,
    max_seqlen_q,
    softmax_scale,
    impl="auto",
):
    """Run shared-KV GBSA on the moba_block_select pair or raw [T,512] IDs."""
    return get_impl_by_name(_ATTN, impl)(
        q,
        k_buffer,
        pages,
        cu_seqlens_q,
        seq_lens,
        block_ids,
        num_kv_heads=num_kv_heads,
        page_size=page_size,
        block_size=block_size,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=softmax_scale,
    )
