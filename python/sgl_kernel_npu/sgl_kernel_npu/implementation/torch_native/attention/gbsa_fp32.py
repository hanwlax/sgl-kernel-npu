"""Fixed-shape paged sparse attention for eager and NPU graph execution."""

import torch


@torch.no_grad()
def gbsa_fp32(q, k, v, sparse_block_idx, sparse_block_count, block_shape, **opts):
    if (
        opts["layout_q"] != "TND"
        or opts["layout_kv"] != "PA_BBND"
        or opts["layout_sparse_pattern"] != 4
        or opts["quant_mode"] != 0
        or opts["mask_mode"] not in (0, 1)
        or opts["residual_block_mode"] not in (0, 1)
        or block_shape[0] != 1
        or opts["attn_mask"] is not None
        or opts["win_left"] != -1
        or opts["win_right"] != -1
    ):
        raise NotImplementedError(
            "fp32 requires unquantized TND/PA_BBND, pattern 4, one query per block and mask 0/1"
        )
    cu, lengths, pages = opts["cu_seqlens_q"], opts["seqused_kv"], opts["block_table"]
    if cu is None or lengths is None or pages is None:
        raise ValueError("cu_seqlens_q, seqused_kv and block_table are required")
    rows, heads, dim = q.shape
    num_pages, page_size, kv_heads, _ = k.shape
    width = block_shape[1]
    if (
        heads % kv_heads
        or q.dtype not in (torch.bfloat16, torch.float16)
        or q.dtype != k.dtype
        or k.dtype != v.dtype
        or k.shape != v.shape
        or dim != k.size(-1)
        or width <= 0
    ):
        raise ValueError("invalid grouped attention dimensions or dtype")
    group = heads // kv_heads
    scale = opts["softmax_scale"] or dim**-0.5
    out = torch.zeros_like(q)
    floor = torch.finfo(torch.float32).min
    want_lse = opts["return_softmax_lse"]
    lse = torch.full(
        (rows, heads, 1) if want_lse else (0,),
        floor,
        dtype=torch.float32,
        device=q.device,
    )
    if not rows or not num_pages or not pages.size(1):
        return out, lse
    # Each physical graph row retains its full selection capacity. Never use
    # boolean indexing or copy counts/lengths back to the host during capture.
    nblocks = sparse_block_idx.size(-1)
    ranks = torch.arange(nblocks, device=q.device)
    offsets = torch.arange(width, device=q.device)
    seq_ends = cu[1:].long()
    # Bound peak FP32 KV scratch even for large prefill graphs.
    tile = max(1, min(32, (8 << 20) // (dim * width * (nblocks + 1))))
    for start in range(0, rows, tile):
        stop = min(rows, start + tile)
        pos = torch.arange(start, stop, device=q.device)
        batch = (
            (pos[:, None] >= seq_ends[None, :]).sum(1).clamp_max(lengths.numel() - 1)
        )
        end = seq_ends.index_select(0, batch)
        used = opts["seqused_q"]
        if used is not None:
            end = cu.index_select(0, batch).long() + used.index_select(0, batch).long()
        visible = lengths.index_select(0, batch).long()
        if opts["mask_mode"]:
            visible = visible - (end - pos - 1)
        visible = torch.where(pos < end, visible, 0).clamp_min(0)[:, None]
        table = pages.index_select(0, batch)
        for head in range(kv_heads):
            ids = sparse_block_idx[head, start:stop].long()
            keep = (ranks[None, :] < sparse_block_count[head, start:stop, None]) & (
                ids >= 0
            )
            tokens = (torch.where(keep, ids, -1)[:, :, None] * width + offsets).flatten(
                1
            )
            if opts["residual_block_mode"]:
                tail = (visible // width) * width + offsets
                tokens = torch.cat((tokens, tail), dim=1)
            if not tokens.size(1):
                continue
            valid = (tokens >= 0) & (tokens < visible)
            tokens = torch.where(valid, tokens, 0)
            page = table.gather(
                1, (tokens // page_size).clamp_max(table.size(1) - 1)
            ).long()
            valid = valid & (page >= 0) & (page < num_pages)
            # Padded entries must not leak NaNs from uninitialized cache slots.
            slots = torch.where(valid, page * page_size + tokens % page_size, 0)

            def gather(cache):
                data = cache[slots // page_size, slots % page_size, head].float()
                return data.masked_fill(~valid[:, :, None], 0.0)

            keys = gather(k)
            values = keys if k is v else gather(v)
            h = slice(head * group, (head + 1) * group)
            scores = torch.bmm(q[start:stop, h].float(), keys.transpose(1, 2)) * scale
            scores = scores.masked_fill(~valid[:, None, :], floor)
            probs = scores.softmax(-1).masked_fill(~valid[:, None, :], 0.0)
            out[start:stop, h] = torch.bmm(probs, values).to(q.dtype)
            if want_lse:
                lse[start:stop, h] = torch.where(
                    valid.any(1)[:, None, None],
                    scores.logsumexp(-1, keepdim=True),
                    floor,
                )
    return out, lse
