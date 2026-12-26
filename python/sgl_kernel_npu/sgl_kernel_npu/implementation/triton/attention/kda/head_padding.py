# SPDX-License-Identifier: Apache-2.0
"""KDA projection and V-first slot transfers. One program covers a tile of rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pad(x, y, rows, K: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    r = i // P
    d = i % P
    value = tl.load(x + r * K + d, (r < rows) & (d < K), 0)
    tl.store(y + i, value, r < rows)


def resize(x, dim, axis=-1):
    # For K-first state, pad/crop a contiguous K*V slab per head.
    shape = list(x.shape)
    shape[axis] = dim
    y = x.new_empty(shape)
    if y.numel():
        stride = 1 if axis == -1 else x.size(-1)
        _pad[(triton.cdiv(y.numel(), 4096),)](
            x.contiguous(),
            y,
            y.numel() // (dim * stride),
            x.size(axis) * stride,
            dim * stride,
            4096,
        )
    return y


@triton.jit
def _normalize(
    q,
    k,
    g,
    oq,
    ok,
    og,
    rows,
    K: tl.constexpr,
    P: tl.constexpr,
    BR: tl.constexpr,
    BD: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    d = tl.arange(0, BD)
    src = r[:, None] * K + d[None, :]
    dst = r[:, None] * P + d[None, :]
    valid = (r[:, None] < rows) & (d[None, :] < K)
    mask = (r[:, None] < rows) & (d[None, :] < P)
    a = tl.load(q + src, valid, 0).to(tl.float32)
    b = tl.load(k + src, valid, 0).to(tl.float32)
    tl.store(oq + dst, a * tl.rsqrt(tl.sum(a * a, 1) + 1e-6)[:, None], mask)
    tl.store(ok + dst, b * tl.rsqrt(tl.sum(b * b, 1) + 1e-6)[:, None], mask)
    if g is not None:
        tl.store(og + dst, tl.load(g + src, valid, 0), mask)


def normalize(q, k, g, target):
    shape = (*q.shape[:-1], target)
    oq, ok = q.new_empty(shape), k.new_empty(shape)
    # The model has equal head counts. Grouped KDA has more g rows than q/k.
    fused = g.shape == q.shape
    og = g.new_empty(shape) if fused else resize(g, target)
    rows = q.numel() // q.size(-1)
    if rows:
        _normalize[(triton.cdiv(rows, 16),)](
            q.contiguous(),
            k.contiguous(),
            g.contiguous() if fused else None,
            oq,
            ok,
            og,
            rows,
            q.size(-1),
            target,
            16,
            triton.next_power_of_2(target),
        )
    return oq, ok, og


@triton.jit
def _state(
    pool,
    packed,
    slots,
    capacity,
    stride,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    WRITE: tl.constexpr,
    BR: tl.constexpr,
    BD: tl.constexpr,
):
    i = tl.program_id(0)
    r = tl.program_id(1) * BR + tl.arange(0, BR)
    d = tl.arange(0, BD)
    slot = tl.load(slots + i).to(tl.int64)
    # Negative source indices read slot 0. Never redirect writes to slot 0.
    a = tl.maximum(slot, 0) * stride + r[:, None] * K + d[None, :]
    b = (i.to(tl.int64) * ROWS + r[:, None]) * P + d[None, :]
    valid = (r[:, None] < ROWS) & (d[None, :] < K) & (slot < capacity)
    if WRITE:
        if (slot >= 0) & (slot < capacity):
            tl.store(pool + a, tl.load(packed + b, valid, 0), valid)
    else:
        tl.store(
            packed + b,
            tl.load(pool + a, valid, 0),
            (r[:, None] < ROWS) & (d[None, :] < P),
        )


def transfer(pool, slots, target, final=None):
    n = slots.numel()
    cap, h, v, k = pool.shape
    if cap < 1 or not pool[0].is_contiguous():
        raise ValueError("expected contiguous [H,V,K] per pool slot")
    packed = (
        pool.new_empty((n, h, v, target), dtype=torch.float32)
        if final is None
        else final.contiguous()
    )
    _state[(n, triton.cdiv(h * v, 32))](
        pool,
        packed,
        slots.contiguous(),
        cap,
        pool.stride(0),
        h * v,
        k,
        target,
        final is not None,
        32,
        triton.next_power_of_2(target),
    )
    return packed


@triton.jit
def _boundaries(x, y, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(y + i, tl.load(x + i, i < n, 0).to(tl.int64), i < n)


def boundaries(x):
    if x.dtype == torch.int64:
        return x.contiguous()
    y = x.new_empty(x.shape, dtype=torch.int64)
    _boundaries[(triton.cdiv(x.numel(), 256),)](x.contiguous(), y, x.numel(), 256)
    return y
