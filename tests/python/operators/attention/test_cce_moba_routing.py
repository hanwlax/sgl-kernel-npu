# SPDX-License-Identifier: Apache-2.0
"""MoBA query layout, routing and decode boundaries on Ascend 950."""

import pytest
import torch
from sgl_kernel_npu.implementation.cce import HAS_MOBA_ROUTING
from sgl_kernel_npu.implementation.cce.attention import moba as cce_moba
from sgl_kernel_npu.implementation.triton.attention.moba import decode_boundaries
from sgl_kernel_npu.operators.attention import moba
from sgl_kernel_npu.operators.utils.registry import get_impl, list_impls

pytestmark = pytest.mark.skipif(
    not HAS_MOBA_ROUTING, reason="requires cce_moba_routing"
)


@pytest.fixture(autouse=True)
def cpu_factory():
    with torch.device("cpu"):
        yield


def test_cce_dispatch():
    assert moba._kernels() is cce_moba
    for op in (
        moba.select_moba_blocks_graph_safe,
        moba.update_moba_route_cache,
        moba.update_moba_route_cache_graph_safe,
        moba.rebuild_moba_route_keys,
    ):
        assert get_impl(op, "auto") is get_impl(op, "cce")
        assert list_impls(op) == ["auto", "cce"]


def test_missing_routing(monkeypatch):
    monkeypatch.setattr(moba, "HAS_MOBA_ROUTING", False)
    with pytest.raises(RuntimeError, match="cce_moba_routing"):
        moba.pool_moba_query(torch.ones(1, 2, 256), 2)


def test_decode_boundaries():
    assert decode_boundaries is cce_moba.decode_boundaries
    ids = torch.tensor([2, -1, 0, 8], dtype=torch.int32).npu()
    assert decode_boundaries(ids).tolist() == [0, 1, 2, 3, 4]
    assert decode_boundaries(ids[:0]).tolist() == [0]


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
        scores = torch.ops.npu.cce_moba_route_scores(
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
    out = torch.ops.npu.cce_moba_route_scores(
        q.npu(), keys, table.npu()[:, :width], pos.npu(), lens.npu(), 4, width, width
    )
    expected = (q @ keys.cpu().float().T).gather(1, table[:, :width].long())
    expected.masked_fill_(torch.arange(width)[None] >= pos[:, None] // 4, -torch.inf)
    expected[lens == 0] = -torch.inf
    torch.testing.assert_close(out.cpu(), expected, atol=6e-5, rtol=1e-5)
