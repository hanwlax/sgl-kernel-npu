# SPDX-License-Identifier: Apache-2.0
"""Operator-level compatibility checks for the Ascend 950 CCE wheel."""

import pytest
import torch
from sgl_kernel_npu.implementation.cce import LEXUS25_ENABLED, lexus25
from sgl_kernel_npu.implementation.triton.attention.moba import (
    decode_boundaries,
    mapped_rows,
)
from sgl_kernel_npu.operators import attention
from sgl_kernel_npu.operators.attention import moba
from sgl_kernel_npu.operators.quant import dequant_mxfp8_weight
from sgl_kernel_npu.operators.utils.registry import get_impl

pytestmark = pytest.mark.skipif(
    not LEXUS25_ENABLED, reason="requires a wheel with cce_lexus25"
)


@pytest.fixture(autouse=True)
def cpu_factory():
    with torch.device("cpu"):
        yield


def test_cce_dispatch():
    assert moba._kernels() is lexus25
    for op in (
        attention.qsa_sort_count_groups,
        moba.select_moba_blocks_graph_safe,
        moba.update_moba_route_cache,
        moba.update_moba_route_cache_graph_safe,
        moba.rebuild_moba_route_keys,
        dequant_mxfp8_weight,
    ):
        assert get_impl(op, "auto") is get_impl(op, "cce")
        assert get_impl(op, "triton") is not get_impl(op, "cce")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_projection_and_pool(dtype):
    x = torch.randn(5, 8 * 256).to(dtype)
    packed = moba.reorder_moba_query(x.npu(), 8)
    expected = torch.cat(
        [x[:, :1536].reshape(5, 8, 192), x[:, 1536:].reshape(5, 8, 64)], -1
    )
    torch.testing.assert_close(packed.cpu(), expected, atol=0, rtol=0)
    result = moba.pool_moba_query(packed[:, ::2], 4)
    torch.testing.assert_close(result.cpu(), expected[:, ::2].float().mean(1))


@pytest.mark.parametrize("width", [7, 64, 256])
@pytest.mark.parametrize("rows", [3, 19])
def test_scores(rows, width):
    # Check all scores, including masked and split-pitch tail columns.
    torch.manual_seed(302)
    q = torch.randn(rows, width)
    keys = torch.randn(41, width).bfloat16()
    ids = torch.randint(-10, 56, (rows, 49), dtype=torch.int32)
    pos = torch.arange(rows) * 17 + 4
    lengths = pos.int() + 1
    lengths[-1] = 0
    for shared in (True, False):
        table = ids[0] if shared else ids
        scores = torch.ops.npu.lexus25_scores(
            q.npu(),
            keys.npu(),
            table.npu(),
            pos.npu(),
            None if shared else lengths.npu(),
            4,
            43,
            64,
        )
        ref = torch.full((rows, 64), -torch.inf)
        for i in range(rows):
            cur = min(43, int(pos[i]) // 4)
            if not shared and lengths[i] == 0:
                continue
            idx = ids[0 if shared else i, :cur].long().clamp(0, 40)
            ref[i, :cur] = keys[idx].float() @ q[i]
        torch.testing.assert_close(scores.cpu(), ref, atol=2e-5, rtol=1e-5)


def test_split_decode_and_invalid_rows():
    n = 65537
    keys = torch.arange(n, dtype=torch.float32).view(-1, 1)
    ids = torch.arange(n).repeat(3, 1)
    ids[1] = ids[1].flip(0)
    pos = torch.full((3,), 4 * n)
    lens = torch.tensor([4 * n + 1, 4 * n + 1, 0], dtype=torch.int32)
    selected = moba.select_moba_blocks_graph_safe(
        torch.ones(3, 1).npu(), pos.npu(), lens.npu(), ids.npu(), keys.npu()
    ).cpu()
    assert selected[:, 0].tolist() == [n, n, 0]
    assert selected[0, 1:].tolist() == list(range(n - 1, n - 512, -1))
    assert selected[1, 1:].tolist() == list(range(511))
    assert (selected[2, 1:] == -1).all()


def test_rows_boundaries_and_scale():
    x = torch.arange(4 * 259).float().reshape(4, 1, 259)
    ids = torch.tensor([2, -1, 0, 8], dtype=torch.int32).npu()
    assert decode_boundaries(ids).tolist() == [0, 1, 2, 3, 4]
    assert decode_boundaries(ids[:0]).tolist() == [0]
    for scale in (2.0, torch.tensor([2.0]).npu()):
        pool = torch.full((3, 1, 259), -7.0, dtype=torch.bfloat16).npu()
        assert mapped_rows(x.npu(), ids, pool, scale) is pool
        ref = torch.full_like(pool.cpu(), -7.0)
        ref[[2, 0]] = (x[[0, 2]] / 2).bfloat16()
        torch.testing.assert_close(pool.cpu(), ref)
        read = mapped_rows(pool, ids)
        expect = torch.zeros_like(x).bfloat16()
        expect[[0, 2]] = ref[[2, 0]]
        torch.testing.assert_close(read.cpu(), expect)


def test_sort_duplicates_padding_and_tails():
    x = torch.randint(-100, 200, (119, 512), dtype=torch.int32)
    x[0] = -1
    x[1] = torch.arange(511, -1, -1, dtype=torch.int32)
    y, counts = attention.qsa_sort_count_groups(x.npu())
    expected = x.masked_fill(x < 0, 16777215).sort(dim=-1).values
    torch.testing.assert_close(y.cpu(), expected.unsqueeze(0))
    torch.testing.assert_close(counts.cpu(), (x >= 0).sum(-1).int().unsqueeze(0))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_strided_state_slots(dtype):
    pool = torch.randn(8, 3, 128, 64).to(dtype)
    storage = pool.npu()
    slots = torch.tensor([1, -1, 3, 9], dtype=torch.int32).npu()
    packed = lexus25.transfer(storage[::2], slots, 128)
    expected = torch.zeros(4, 3, 128, 128)
    expected[:3, :, :, :64] = pool[[2, 0, 6]].float()
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
    updates = torch.randn_like(expected)
    lexus25.transfer(storage[::2], slots, 128, updates.npu())
    pool[[2, 6]] = updates[[0, 2], :, :, :64].to(dtype)
    torch.testing.assert_close(storage.cpu(), pool, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mxfp8_all_bytes(dtype):
    w = torch.arange(256, dtype=torch.uint8).repeat(8, 1).view(torch.float8_e4m3fn)
    s = torch.tensor([0, 120, 126, 127, 128, 131, 135, 255], dtype=torch.uint8)
    scales = s[:, None].expand(-1, 8).contiguous()
    ref = (
        w.float() * (scales.int() << 23).view(torch.float32).repeat_interleave(32, -1)
    ).to(dtype)
    actual = dequant_mxfp8_weight(w.npu(), scales.npu(), dtype)
    torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("unaligned", [False, True])
def test_decode_many_queries_with_strided_routes(unaligned):
    # Exercise multiple waves of query rows, as well as a valid contiguous
    # BF16 view whose first vector is not 16-byte aligned.
    rows, width = 73, 1031
    torch.manual_seed(621)
    q = torch.randn(rows, 256)
    storage = torch.randn(width * 256 + 1).bfloat16()
    keys = storage.npu().narrow(0, int(unaligned), width * 256).view(width, 256)
    table = torch.randint(0, width, (rows, width + 5), dtype=torch.int32)
    pos = torch.arange(rows).int() * 65
    lens = pos + 1
    lens[::5] = 0
    out = torch.ops.npu.lexus25_scores(
        q.npu(), keys, table.npu()[:, :width], pos.npu(), lens.npu(), 4, width, width
    )
    expected = (q @ keys.cpu().float().T).gather(1, table[:, :width].long())
    expected.masked_fill_(torch.arange(width)[None] >= pos[:, None] // 4, -torch.inf)
    expected[lens == 0] = -torch.inf
    torch.testing.assert_close(out.cpu(), expected, atol=6e-5, rtol=1e-5)
