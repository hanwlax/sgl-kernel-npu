# SPDX-License-Identifier: Apache-2.0
"""Single-KV-head MoBA routing. All offsets into a KV pool use int64."""

import torch
import triton
import triton.language as tl


@triton.jit
def _route_mean(
    keys,
    cache,
    ids,
    positions,
    lengths,
    full_blocks,
    GRAPH: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(ids + row).to(tl.int64)
    if positions is not None:
        pos = tl.load(positions + row)
        active = (
            (pos > 0 if GRAPH else pos >= 0)
            if lengths is None
            else tl.load(lengths + row) > 0
        )
        complete = (pos >= 0) & (pos % BLOCK == BLOCK - 1)
        aligned = (idx >= 0) & (idx % BLOCK == BLOCK - 1)
        idx = tl.where(active & complete & aligned, idx // BLOCK, -1)
    # Padding never reads the pool or writes a real/scratch row.
    if (idx >= 0) & (idx < full_blocks):
        t = tl.arange(0, BT)
        d = tl.arange(0, BD)
        offset = (idx * BLOCK + t[:, None]) * D + d[None, :]
        x = tl.load(keys + offset, (t[:, None] < BLOCK) & (d[None, :] < D), 0)
        mean = tl.sum(x.to(tl.float32), axis=0) / BLOCK
        tl.store(cache + idx * D + d, mean, d < D)


def route_mean(keys, cache, ids, block_size, positions=None, lengths=None, graph=False):
    if not ids.numel():
        return
    dim = keys.size(1)
    _route_mean[(ids.numel(),)](
        keys,
        cache,
        ids.contiguous(),
        None if positions is None else positions.contiguous(),
        None if lengths is None else lengths.contiguous(),
        keys.size(0) // block_size,
        graph,
        dim,
        block_size,
        triton.next_power_of_2(dim),
        triton.next_power_of_2(block_size),
        multibuffer=False,
    )


@triton.jit
def _current(pos, lengths, row, BLOCK: tl.constexpr):
    cur = tl.maximum(tl.load(pos + row), 0) // BLOCK
    if lengths is not None:
        cur = tl.where(tl.load(lengths + row) > 0, cur, 0)
    return cur.to(tl.int32)


@triton.jit
def _route_scores(
    q,
    keys,
    ids,
    pos,
    lengths,
    out,
    stride,
    width,
    pitch,
    capacity,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    cur = _current(pos, lengths, row, BLOCK)
    valid = (col < width) & (col < cur)
    d = tl.arange(0, BD)
    idx = tl.load(ids + row.to(tl.int64) * stride + col, valid, 0).to(tl.int64)
    idx = tl.maximum(0, tl.minimum(idx, capacity - 1))
    query = tl.load(q + row * D + d, d < D, 0).to(tl.float32)
    k = tl.load(
        keys + idx[:, None] * D + d[None, :], valid[:, None] & (d[None, :] < D), 0
    )
    scores = tl.sum(k.to(tl.float32) * query[None, :], axis=1)
    tl.store(
        out + row * pitch + col, tl.where(valid, scores, -float("inf")), col < pitch
    )


@triton.jit
def _prefill_scores(
    q,
    keys,
    ids,
    pos,
    out,
    rows,
    width,
    pitch,
    capacity,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # All rows in a prefill tile share a single physical route table.
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    cur = tl.maximum(tl.load(pos + r, r < rows, 0), 0) // BLOCK
    idx = tl.load(ids + c, c < width, 0).to(tl.int64)
    idx = tl.maximum(0, tl.minimum(idx, capacity - 1))
    scores = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(D, BK)):
        d = i * BK + tl.arange(0, BK)
        a = tl.load(
            q + r[:, None] * D + d[None, :], (r[:, None] < rows) & (d[None, :] < D), 0
        )
        b = tl.load(keys + idx[:, None] * D + d[None, :], d[None, :] < D, 0)
        scores += tl.dot(
            a.to(tl.float32), tl.trans(b.to(tl.float32)), input_precision="ieee"
        )
    valid = (c[None, :] < width) & (c[None, :] < cur[:, None])
    tl.store(
        out + r[:, None] * pitch + c[None, :],
        tl.where(valid, scores, -float("inf")),
        (r[:, None] < rows) & (c[None, :] < pitch),
    )


@triton.jit
def _pack(
    pos,
    lengths,
    indices,
    ranks,
    out,
    width,
    candidates,
    k,
    BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0)
    cur = _current(pos, lengths, r, BLOCK)
    c = tl.arange(0, BK)
    pick = tl.full((BK,), -1, tl.int32)
    if indices is not None:
        j = tl.maximum(c - 1, 0)
        if ranks is not None:
            j = tl.load(ranks + r * k + j, j < k, 0).to(tl.int32)
        logical = tl.load(indices + r * candidates + j, c <= k, 0).to(tl.int32)
        if ranks is not None:
            logical += j // k * CHUNK
        pick = tl.where((c <= k) & (logical < cur) & (logical < width), logical, -1)
    tl.store(out + r * TOPK + c, tl.where(c == 0, cur, pick), c < TOPK)


def select(q, pos, lengths, ids, keys, block, topk, width, out):
    """Bound score tiles to 4M elements, then reduce long rows in two stages."""
    if not q.size(0):
        return out
    chunk = 8192
    split = width > 65536 and topk <= chunk
    pitch = triton.cdiv(width, chunk) * chunk if split else width
    k = min(topk - 1, width)
    if k and not keys.size(0):
        raise ValueError("empty route cache")
    tile = max(1, (4 << 20) // max(pitch, 1))
    dim = q.size(1)
    bd = triton.next_power_of_2(dim)
    bn = max(1, min(64, 4096 // bd))
    pos = pos.contiguous()
    if lengths is not None:
        lengths = lengths.contiguous()
    if ids.stride(-1) != 1:
        ids = ids.contiguous()
    for lo in range(0, q.size(0), tile):
        x = q[lo : lo + tile].contiguous()
        rows = x.size(0)
        positions = pos[lo : lo + rows]
        lens = None if lengths is None else lengths[lo : lo + rows]
        indices = ranks = None
        candidates = k
        if k:
            scores = x.new_empty((rows, pitch), dtype=torch.float32)
            if lens is None and rows >= 16:
                _prefill_scores[(triton.cdiv(rows, 32), triton.cdiv(pitch, 64))](
                    x,
                    keys,
                    ids,
                    positions,
                    scores,
                    rows,
                    width,
                    pitch,
                    keys.size(0),
                    block,
                    dim,
                    32,
                    64,
                    64,
                )
            else:
                table = ids if lens is None else ids[lo : lo + rows]
                _route_scores[(rows, triton.cdiv(pitch, bn))](
                    x,
                    keys,
                    table,
                    positions,
                    lens,
                    scores,
                    0 if lens is None else ids.stride(0),
                    width,
                    pitch,
                    keys.size(0),
                    block,
                    dim,
                    bd,
                    bn,
                    multibuffer=False,
                )
            values, indices = torch.ops.npu.moba_topk(
                scores.view(-1, chunk) if split else scores, k
            )
            if split:
                candidates = pitch // chunk * k
                _, ranks = torch.ops.npu.moba_topk(values.view(rows, candidates), k)
        _pack[(rows,)](
            positions,
            lens,
            indices,
            ranks,
            out[lo : lo + rows],
            width,
            candidates,
            k,
            block,
            topk,
            chunk,
            triton.next_power_of_2(topk),
        )
    return out


@triton.jit
def _validate(pos, slots, errors, n, capacity, BLOCK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    p = tl.load(pos + i, i < n, -1)
    s = tl.load(slots + i, i < n, -1)
    bad = (
        (p >= 0)
        & (p % BLOCK == BLOCK - 1)
        & ((s < 0) | (s >= capacity) | (s % BLOCK != BLOCK - 1))
    )
    tl.store(errors + tl.program_id(0), tl.max(bad.to(tl.int32), 0))


def validate(pos, slots, capacity, block):
    # Eager is required to reject invalid completed blocks before any store.
    errors = pos.new_empty((triton.cdiv(pos.numel(), 2048),), dtype=torch.int32)
    _validate[(errors.numel(),)](
        pos.contiguous(), slots.contiguous(), errors, pos.numel(), capacity, block, 2048
    )
    if any(errors.tolist()):
        raise RuntimeError(
            "MoBA requires in-range block-aligned KV slots at block ends"
        )


@triton.jit
def _table(
    table,
    columns,
    ids,
    out,
    rows,
    cols,
    s0,
    s1,
    width,
    capacity,
    STEP: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    row = tl.minimum(tl.maximum(tl.load(ids + i), 0), rows - 1).to(tl.int64)
    c = tl.program_id(1) * B + tl.arange(0, B)
    if columns is None:
        j = tl.minimum(c * STEP, cols - 1).to(tl.int64)
    else:
        j = tl.minimum(tl.maximum(tl.load(columns + c, c < width, 0), 0), cols - 1).to(
            tl.int64
        )
    slot = tl.load(table + row * s0 + j * s1, c < width, 0)
    if columns is None:
        idx = tl.minimum(tl.maximum(slot, 0) // STEP, capacity - 1)
    else:
        idx = slot
    tl.store(out + i.to(tl.int64) * width + c, idx, c < width)


def table(x, ids, width, step, capacity, columns=None):
    out = x.new_empty(
        (ids.numel(), width), dtype=torch.int32 if columns is None else x.dtype
    )
    if not out.numel():
        return out
    _table[(ids.numel(), triton.cdiv(width, 512))](
        x,
        columns,
        ids.contiguous(),
        out,
        *x.shape,
        *x.stride(),
        width,
        capacity or 2147483647,
        step,
        512,
    )
    return out


@triton.jit
def _reorder(x, y, H: tl.constexpr, M: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, B)
    src = tl.where(d < M, (r % H) * M + d, H * M + (r % H) * T + d - M)
    val = tl.load(x + (r // H) * H * (M + T) + src, d < M + T, 0)
    tl.store(y + r * (M + T) + d, val, d < M + T)


def reorder(x, h, m, t):
    y = x.new_empty((x.size(0), h, m + t))
    if y.numel():
        _reorder[(x.size(0) * h,)](
            x.contiguous(), y, h, m, t, triton.next_power_of_2(m + t)
        )
    return y


@triton.jit
def _pool(
    q,
    y,
    s0,
    s1,
    divisor,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BH)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    v = tl.load(
        q + r * s0 + h[:, None] * s1 + d[None, :],
        (h[:, None] < H) & (d[None, :] < D),
        0,
    )
    tl.store(y + r * D + d, tl.sum(v.to(tl.float32), 0) / divisor, d < D)


def pool(q, divisor):
    if q.stride(-1) != 1:
        q = q.contiguous()
    n, h, d = q.shape
    out = q.new_empty((n, d), dtype=torch.float32)
    bh = max(2, triton.next_power_of_2(h))
    bd = max(1, min(triton.next_power_of_2(d), 8192 // bh))
    if n:
        _pool[(n, triton.cdiv(d, bd))](
            q, out, q.stride(0), q.stride(1), float(divisor), h, d, bh, bd
        )
    return out


@triton.jit
def _shard(x, y, n, begin, end, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    v = tl.load(x + i - begin, (i >= begin) & (i < end), 0)
    tl.store(y + i, v, i < n)


def shard(x, start, valid, size):
    y = x.new_empty((size * x.size(0), *x.shape[1:]))
    if y.numel():
        stride = x.numel() // x.size(0)
        _shard[(triton.cdiv(y.numel(), 4096),)](
            x.contiguous(), y, y.numel(), start * stride, (start + valid) * stride, 4096
        )
    return y


@triton.jit
def _positive(x, y, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(y + i, tl.maximum(tl.load(x + i, i < n, 0), 1), i < n)


def positive(x):
    y = x.new_empty(x.shape)
    _positive[(triton.cdiv(x.numel(), 256),)](x.contiguous(), y, x.numel(), 256)
    return y


@triton.jit
def _rows(
    x,
    ids,
    y,
    capacity,
    scalar,
    scale_ptr,
    D: tl.constexpr,
    B: tl.constexpr,
    WRITE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    slot = tl.load(ids + r).to(tl.int64)
    d = tl.program_id(1) * B + tl.arange(0, B)
    valid = (slot >= 0) & (slot < capacity)
    if WRITE:
        if valid:
            v = tl.load(x + r * D + d, d < D, 0)
            if scale_ptr is not None:
                v = v.to(tl.float32) / tl.load(scale_ptr).to(tl.float32)
            elif scalar is not None:
                v = v.to(tl.float32) / scalar
            tl.store(y + slot * D + d, v, d < D)
    else:
        v = tl.load(x + slot * D + d, valid & (d < D), 0)
        tl.store(y + r * D + d, v, d < D)


def mapped_rows(x, ids, dst=None, scale=None):
    """Contiguous row gather or masked scatter with optional scalar conversion."""
    write = dst is not None
    if ids.device != x.device or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected device row indices")
    if not write:
        dst = x.new_empty((ids.numel(), *x.shape[1:]))
    if (
        dst.device != x.device
        or not dst.is_contiguous()
        or dst.shape[1:] != x.shape[1:]
        or (write and ids.numel() != x.size(0))
    ):
        raise ValueError("expected compatible source and destination rows")
    if not ids.numel():
        return dst
    n = dst.size(0) if write else x.size(0)
    width = (x.numel() if write else dst.numel()) // ids.numel()
    block = min(4096, max(16, triton.next_power_of_2(width)))
    pointer = scale if isinstance(scale, torch.Tensor) else None
    if pointer is not None and (pointer.numel() != 1 or pointer.device != x.device):
        raise ValueError("expected a scalar scale on the cache device")
    scalar = float(scale) if pointer is None and scale is not None else None
    _rows[(ids.numel(), triton.cdiv(width, block))](
        x.contiguous(), ids.contiguous(), dst, n, scalar, pointer, width, block, write
    )
    return dst


@triton.jit
def _sequence(cu, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(cu + i, i, i < n)


def decode_boundaries(ids):
    cu = ids.new_empty((ids.numel() + 1,), dtype=torch.int64)
    _sequence[(triton.cdiv(cu.numel(), 256),)](cu, cu.numel(), 256)
    return cu
