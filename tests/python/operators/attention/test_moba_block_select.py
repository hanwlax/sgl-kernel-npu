# SPDX-License-Identifier: Apache-2.0
"""Numerical, paging and capture contracts for the fused GBSA selector."""

import itertools

import pytest
import torch
from sgl_kernel_npu.operators import attention
from sgl_kernel_npu.operators.attention import moba

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.npu, "cce_moba_block_select"),
    reason="requires cce_moba_block_select",
)


@pytest.fixture(autouse=True)
def cpu_factory():
    with torch.device("cpu"):
        torch.manual_seed(829)
        yield


def reference(q, pos, table, lens, keys, offsets):
    ids = torch.full((1, len(pos), 512), 16777215, dtype=torch.int32)
    counts = torch.empty(1, len(pos), dtype=torch.int32)
    for r, (lo, hi) in enumerate(itertools.pairwise(offsets)):
        for i in range(lo, hi):
            cur = pos[i].item() // 4 if lens[r] > 0 else 0
            logical = torch.arange(cur)
            if cur > 511:
                physical = table[r, logical // 32] * 32 + logical % 32
                scores = keys[physical].float() @ q[i]
                logical = (
                    scores.argsort(descending=True, stable=True)[:511].sort().values
                )
            ids[0, i, : len(logical)] = logical
            ids[0, i, len(logical)] = cur
            counts[0, i] = len(logical) + 1
    return ids, counts


@pytest.mark.parametrize(
    "width,dtype",
    [
        (512, torch.float16),
        (1056, torch.float32),
        (2144, torch.bfloat16),
        (65568, torch.bfloat16),
    ],
)
def test_packed(width, dtype):
    # Integer products are exactly representable in FP32. Repeated scores
    # exercise tie resolution across warps, tiles and split lists.
    keys = torch.randint(-4, 5, (width + 8, 256)).to(dtype)
    pages = torch.stack([torch.randperm(width // 32) for _ in range(3)]).int()
    q = torch.randint(-3, 4, (7, 256)).float()
    q[4].zero_()
    pos = torch.tensor(
        [
            0,
            4 * 510,
            4 * 511,
            4 * (width - 2),
            4 * (width - 1),
            4 * (width - 1) + 3,
            905,
        ]
    )
    offsets = torch.tensor([0, 5, 5, 7])
    lens = torch.tensor([4 * width, 0, 4 * width], dtype=torch.int32)
    expected = reference(q, pos, pages, lens, keys, offsets)
    # A sliced table must retain its physical row stride.
    table = torch.empty(3, pages.size(1) + 2, dtype=torch.int32, device="npu")[:, :-2]
    table.copy_(pages)
    result = attention.moba_block_select(
        q.npu(), pos.npu(), table, lens.npu(), keys.npu(), cu_seqlens_q=offsets.npu()
    )
    for x, y in zip(result, expected):
        torch.testing.assert_close(x.cpu(), y, rtol=0, atol=0)


def test_decode_graph():
    width = 4096
    keys = torch.randint(-1, 2, (width, 256)).bfloat16()
    q = torch.randint(-1, 2, (3, 256)).float()
    pages = torch.arange(width // 32).int().repeat(3, 1)
    pos = torch.tensor([0, 2048, 3333], dtype=torch.int32)
    lengths = pos + 1
    args = [x.npu() for x in (q, pos, pages, lengths, keys)]
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        attention.moba_block_select(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = attention.moba_block_select(*args)
    for p in (2048, 4 * width - 1, 7):
        pos[:] = torch.tensor([p, 9091, 5002])
        lengths[:] = torch.tensor([p + 1, 0, 5003])
        pages[0] = pages[0].roll(11)
        for dst, src in zip(args[1:4], (pos, pages, lengths)):
            dst.copy_(src)
        graph.replay()
        torch.npu.synchronize()
        for x, y in zip(actual, reference(q, pos, pages, lengths, keys, range(4))):
            torch.testing.assert_close(x.cpu(), y, rtol=0, atol=0)


def test_gbsa_consumes_selection(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected standalone TopK or QSA sort")

    monkeypatch.setattr(attention, "qsa_sort_count_groups", forbidden)
    monkeypatch.setattr(torch.ops.npu, "moba_topk", forbidden)
    length = 2223
    kv = torch.randn(18, 128, 1, 256, dtype=torch.bfloat16)
    pages = torch.randperm(18).int()[None]
    q = torch.randn(3, 32, 256, dtype=kv.dtype)
    lens = torch.tensor([length], dtype=torch.int32)
    cu = torch.tensor([0, 3])
    pos = torch.arange(length - 3, length)
    keys = kv.float().reshape(-1, 4, 256).mean(1).bfloat16()
    ids, counts = moba.moba_block_select(
        moba.pool_moba_query(q.npu(), 32),
        pos.npu(),
        pages.npu(),
        lens.npu(),
        keys.npu(),
        cu_seqlens_q=cu.npu(),
    )
    y = moba.moba_block_sparse_attention(
        q.npu(),
        kv.npu(),
        pages.npu(),
        cu.npu(),
        lens.npu(),
        (ids, counts),
        num_kv_heads=1,
        page_size=128,
        block_size=4,
        max_seqlen_q=3,
        softmax_scale=0.0625,
    )
    logical = kv[pages[0].long()].reshape(-1, 256).float()
    for i in range(3):
        cols = (ids.cpu()[0, i, :, None].long() * 4 + torch.arange(4)).flatten()
        visible = logical[cols[cols <= pos[i]]]
        ref = ((q[i].float() @ visible.T) / 16).softmax(-1) @ visible
        torch.testing.assert_close(y[i].cpu().float(), ref, atol=0.016, rtol=0.02)


def test_shapes():
    x = torch.empty(0, 256, device="npu")
    p = torch.empty(0, dtype=torch.int32, device="npu")
    pages = torch.empty(0, 1, dtype=torch.int32, device="npu")
    keys = torch.empty(32, 256, device="npu")
    ids, counts = moba.moba_block_select(x, p, pages, p, keys)
    assert ids.shape == (1, 0, 512) and counts.shape == (1, 0)
    with pytest.raises(RuntimeError, match="pooled"):
        moba.moba_block_select(x[:, :64], p, pages, p, keys)
    with pytest.raises(RuntimeError, match="pages"):
        moba.moba_block_select(x, p, pages.long(), p, keys)


def test_large_prefill_reuses_blocks():
    keys = torch.randint(-2, 3, (4096, 256)).bfloat16()
    q = torch.randint(-2, 3, (131, 256)).float()
    q[0].zero_()  # All candidates tie across all 16 warps.
    pages = torch.randperm(128).int()[None]
    lengths = torch.tensor([16383], dtype=torch.int32)
    pos = torch.arange(16252, 16383)
    cu = torch.tensor([0, 131])
    ids, counts = moba.moba_block_select(
        q.npu(),
        pos.npu(),
        pages.npu(),
        lengths.npu(),
        keys.npu(),
        cu_seqlens_q=cu.npu(),
    )
    for x, y in zip((ids, counts), reference(q, pos, pages, lengths, keys, [0, 131])):
        torch.testing.assert_close(x.cpu(), y, atol=0, rtol=0)
