"""MoBA unit tests and Ascend integration including real graph replay."""

import importlib

import pytest
import torch
from sgl_kernel_npu.operators.attention import moba as m


@pytest.fixture(autouse=True)
def cpu_reference_device():
    # The repository fixture defaults factories to NPU. Only the reference
    # inputs use this default, and kernel inputs explicitly select the NPU.
    with torch.device("cpu"):
        yield


def test_layout_and_tables():
    x = torch.arange(2 * 3 * 256, device="npu", dtype=torch.float32).view(2, -1)
    y = m.reorder_moba_query(x, 3)
    for h in range(3):
        torch.testing.assert_close(y[:, h, :192], x[:, 192 * h : 192 * (h + 1)])
        torch.testing.assert_close(
            y[:, h, 192:], x[:, 576 + 64 * h : 576 + 64 * (h + 1)]
        )
    table = torch.stack([torch.arange(256) + 256, torch.arange(256)]).npu()
    req = torch.tensor([1, 0]).npu()
    raw = m._moba_gather_req_table_columns(
        table, req, torch.tensor([-1, 5, 999], device="npu")
    )
    assert raw.tolist() == [[0, 5, 255], [256, 261, 511]]
    pages = m.build_moba_page_table(table, req, 256)
    assert pages.tolist() == [[0, 1], [2, 3]]
    assert torch.equal(
        pages, m.moba_decode_page_table(table, req, max_pages=2, num_pages=4)
    )
    ids = m.moba_decode_route_ids(
        table, torch.tensor([0, -1, 10]).npu(), max_blocks=3, num_route_blocks=66
    )
    assert ids.tolist() == [[64, 65, 65], [64, 65, 65], [0, 1, 2]]
    assert m.moba_request_slices([5, 0, 9], [2, 1, 3], num_real=5) == [
        (0, 0, 2, 5),
        (2, 3, 5, 9),
    ]
    assert m.moba_request_slices([1], [1], num_real=0) == []


def test_shards_and_pooling():
    class Group:
        world_size = 2

        def all_reduce(self, x):
            if x.size(0) == 4:
                assert x.flatten().tolist() == [0, 0, 3, 0]
                return x + x.new_tensor([[1], [2], [0], [0]])
            return x + 10

    x = m.gather_moe_row_shards(torch.tensor([[3], [77]]).npu(), 3, 1, Group())
    assert x.tolist() == [[1], [2], [3]]
    assert m.pool_moba_query(torch.ones(1, 2, 1).npu(), 4, Group()).item() == 3


@pytest.mark.parametrize("scratch", [1, 5])
@pytest.mark.parametrize("device,impl", [("npu", "auto"), ("npu", "triton")])
def test_route_update(scratch, device, impl):
    keys = (
        torch.arange(13 * 256, dtype=torch.float32)
        .view(13, 1, 256)
        .bfloat16()
        .to(device)
    )
    args = {
        "num_kv_heads": 1,
        "head_dim": 256,
        "block_size": 4,
        "scratch_rows": scratch,
    }
    cache = m.ensure_moba_route_cache(None, keys, **args).fill_(-7)
    assert m.ensure_moba_route_cache(cache, keys, **args) is cache
    assert cache.shape == (4 + scratch, 256)
    pos = torch.tensor([3, 4, 7, 3, 11], device=device)
    slots = torch.tensor([11, 4, 3, -100, 9999], device=device)
    expected = cache.cpu().clone()
    means = keys[:12].cpu().view(3, 4, 256).float().mean(1).bfloat16()
    expected[0], expected[2] = means[0], means[2]
    m.update_moba_route_cache(keys, cache, pos, slots, num_tokens=3, impl=impl)
    torch.testing.assert_close(cache.cpu(), expected)
    with pytest.raises(RuntimeError, match="block-aligned"):
        m.update_moba_route_cache(keys, cache, pos, slots + 1, num_tokens=1, impl=impl)
    cache.fill_(-7)
    lens = torch.tensor([4, 5, 8, 0, 0], dtype=torch.int32, device=device)
    m.update_moba_route_cache_graph_safe(keys, cache, pos, slots, lens, impl=impl)
    torch.testing.assert_close(cache.cpu(), expected)
    m.rebuild_moba_route_keys(keys, cache, torch.tensor([1], device=device), impl=impl)
    torch.testing.assert_close(cache[:3].cpu(), means)
    grown = m.ensure_moba_route_cache(cache, keys.float(), **args)
    torch.testing.assert_close(grown.cpu(), cache.cpu().float())


@pytest.mark.parametrize("width", [0, 9, 65537])
@pytest.mark.parametrize("device,impl", [("npu", "auto"), ("npu", "triton")])
def test_selection(width, device, impl):
    keys = (
        torch.arange(width + 1, dtype=torch.float32, device=device)[:, None]
        .expand(-1, 16)
        .contiguous()
    )
    ids = torch.arange(width - 1, -1, -1, device=device, dtype=torch.int32)
    pos = torch.tensor([0, 4 * min(width, 2), 4 * width], device=device)
    q = torch.ones(3, 16, device=device)
    q[2].neg_()
    expected = torch.full((3, 5), -1, dtype=torch.int32)
    for i, cur in enumerate([0, min(width, 2), width]):
        expected[i, 0] = cur
        count = min(4, cur)
        expected[i, 1 : 1 + count] = (
            torch.arange(count) if i != 2 else cur - 1 - torch.arange(count)
        )
    actual = m.select_moba_blocks(q, pos, ids, keys, topk=5)
    torch.testing.assert_close(actual.cpu(), expected)
    pos[0] = 103
    graph = m.select_moba_blocks_graph_safe(
        q,
        pos,
        torch.tensor([0, 9, 4 * width + 1], device=device),
        ids.expand(3, -1),
        keys,
        topk=5,
        impl=impl,
    )
    torch.testing.assert_close(graph.cpu(), expected)


def _attention(q, kv, ids, pages, lens, cu, max_q, impl="auto", page_size=256):
    return m.moba_block_sparse_attention(
        q,
        kv,
        pages,
        cu,
        lens,
        ids,
        num_kv_heads=1,
        page_size=page_size,
        block_size=4,
        max_seqlen_q=max_q,
        softmax_scale=q.size(-1) ** -0.5,
        impl=impl,
    )


@pytest.mark.parametrize("length", [512, 2100])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_paged_attention(length, dtype, monkeypatch):
    # The generic precision override must not route MoBA into a native backend.
    gbsa = importlib.import_module(
        "sgl_kernel_npu.operators.attention.generic_block_sparse_attention"
    )
    monkeypatch.setenv("SGL_KERNEL_NPU_GBSA_PRECISION", "fp32")

    def reject_fp32(*args, **kwargs):
        pytest.fail("MoBA must dispatch directly to CANN GBSA")

    monkeypatch.setattr(gbsa, "_fp32_impl", reject_fp32)
    torch.manual_seed(103)
    n = length if length == 512 else 3
    p = (length + 255) // 256
    kv = torch.randn(p, 256, 1, 256, dtype=dtype)
    q = torch.randn(n, 32, 256, dtype=dtype)
    pages = torch.arange(p * 2 - 1, -1, -1, dtype=torch.int32).view(1, -1)
    logical = kv.view(-1, 128, 256).index_select(0, pages[0].long()).flatten(0, 1)
    means = logical.float().view(-1, 4, 256).mean(1).to(dtype)
    pos = torch.arange(length - n, length)
    ids = m.select_moba_blocks(
        q.float().mean(1).npu(),
        pos.npu(),
        torch.arange(means.size(0)).npu(),
        means.npu(),
    ).cpu()
    args = (
        q,
        kv,
        ids,
        pages,
        torch.tensor([length], dtype=torch.int32),
        torch.tensor([0, n]),
    )
    scores = (q.float() @ logical.float().T) / 16
    allowed = torch.zeros((n, means.size(0) + 1), dtype=torch.bool)
    allowed.scatter_(1, ids.long().remainder(allowed.size(1)), True)
    mask = allowed[:, :-1].repeat_interleave(4, dim=1) & (
        torch.arange(logical.size(0))[None, :] <= pos[:, None]
    )
    ref = (
        scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1) @ logical.float()
    )
    ref = ref.to(q.dtype)
    actual = _attention(*(x.to("npu") for x in args), n)
    torch.testing.assert_close(actual.cpu(), ref, atol=0.016, rtol=0.02)
    with pytest.raises(ValueError, match="multiple"):
        _attention(*args, n, page_size=32)
    with pytest.raises(ValueError, match="dtypes"):
        _attention(q, kv.float(), *args[2:], n)


def test_graph_replay():
    torch.manual_seed(1222)
    kv = torch.randn(512, 1, 256, dtype=torch.bfloat16, device="npu")
    q = torch.randn(2, 32, 256, dtype=kv.dtype, device="npu")
    cache = kv.new_zeros((129, 256))
    req = torch.tensor([0, -1], device="npu")
    table = torch.arange(512, dtype=torch.int32, device="npu").view(2, 256)
    pos = torch.tensor([3, 7], device="npu")
    slots = torch.tensor([3, -999], device="npu")
    lens = torch.tensor([4, 0], dtype=torch.int32, device="npu")
    cu = torch.arange(3, device="npu")

    def run():
        m.update_moba_route_cache_graph_safe(kv, cache, pos, slots, lens)
        routes = m.moba_decode_route_ids(
            table, req, max_blocks=64, num_route_blocks=128
        )
        pages = m.moba_decode_page_table(table, req, max_pages=2, num_pages=4)
        ids = m.select_moba_blocks_graph_safe(
            m.pool_moba_query(q, 32), pos, lens, routes, cache
        )
        return ids, _attention(q, kv, ids, pages, lens, cu, 1)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        ids, output = run()
    for i in (0, 1):
        req.copy_(torch.tensor([i, -1]))
        pos.copy_(torch.tensor([7, 100]))
        slots.copy_(torch.tensor([i * 256 + 7, 3]))
        lens.copy_(torch.tensor([8, 0], dtype=torch.int32))
        graph.replay()
        torch.npu.synchronize()
        assert ids[:, :3].cpu().tolist() == [[1, 0, -1], [0, -1, -1]]
        x = kv[i * 256 : i * 256 + 8, 0].cpu().float()
        torch.testing.assert_close(cache[64 * i + 1].cpu(), x[4:].mean(0).bfloat16())
        torch.testing.assert_close(cache[-1].cpu(), torch.zeros(256, dtype=kv.dtype))
        ref = ((q[0].cpu().float() @ x.T) / 16).softmax(-1) @ x
        torch.testing.assert_close(output[0].cpu().float(), ref, atol=0.02, rtol=0.02)


def test_distinct_routes_across_decode_rows():
    keys = (
        torch.arange(12, device="npu", dtype=torch.float32)[:, None]
        .expand(-1, 256)
        .contiguous()
    )
    routes = torch.tensor(
        [[6, 8, 4, 2], [3, 1, 9, 10], [11, 9, 8, 7]], device="npu", dtype=torch.int32
    )
    pos = torch.tensor([12, 16, 16], device="npu")
    lengths = torch.tensor([13, 17, 0], device="npu", dtype=torch.int32)
    actual = m.select_moba_blocks_graph_safe(
        torch.ones(3, 256, device="npu"), pos, lengths, routes, keys, topk=4
    )
    assert actual.cpu().tolist() == [[3, 1, 0, 2], [4, 3, 2, 0], [0, -1, -1, -1]]


def test_no_scratch_no_write():
    keys = torch.ones(8, 256, device="npu", dtype=torch.float16)
    cache = keys.new_zeros((2, 256))
    slot = torch.tensor([3], device="npu")
    m.update_moba_route_cache_graph_safe(keys, cache, slot, slot)
    assert not cache.cpu().count_nonzero()


def test_graph_update_without_lengths():
    keys = torch.randn(8, 256, device="npu", dtype=torch.float16)
    pos = torch.tensor([0, 7], device="npu", dtype=torch.int32)
    cache = keys.new_zeros(3, 256)
    m.update_moba_route_cache_graph_safe(keys, cache, pos, pos)
    assert not cache[0].cpu().count_nonzero()
    torch.testing.assert_close(cache[1].cpu(), keys[4:].cpu().float().mean(0).half())


@pytest.mark.parametrize("rows,width", [(35, 903), (17, 65539)])
def test_prefill_permuted_blocks(rows, width):
    torch.manual_seed(142)
    q = torch.randn(rows, 256)
    positions = torch.linspace(0, width * 4, rows).long()
    mapping = torch.randperm(width, dtype=torch.int32)
    keys = torch.randn(width, 256, dtype=torch.bfloat16)
    expected = q @ keys[mapping.long()].float().T
    expected.masked_fill_(
        torch.arange(width)[None, :] >= positions[:, None] // 4, -torch.inf
    )
    top = expected.topk(511).values
    out = torch.empty(rows, 512, device="npu", dtype=torch.int32)
    ids = m.select_moba_blocks(
        q.npu(), positions.npu(), mapping.npu(), keys.npu(), out=out
    )
    assert ids.data_ptr() == out.data_ptr()
    actual = ids.cpu().long()
    torch.testing.assert_close(actual[:, 0], positions // 4)
    hist = actual[:, 1:]
    assert torch.equal(hist == -1, top.isneginf())
    chosen = expected.gather(1, hist.clamp_min(0)).masked_fill(hist == -1, -torch.inf)
    torch.testing.assert_close(chosen, top, atol=1e-4, rtol=1e-5)


def test_current_only_and_strided_request_table():
    table = torch.arange(1024, device="npu", dtype=torch.int64).view(2, 512)[:, ::2]
    req = torch.tensor([1, 0], device="npu")
    ids = m.moba_decode_route_ids(table, req, max_blocks=5, num_route_blocks=256)
    assert ids.tolist() == [[128, 130, 132, 134, 136], [0, 2, 4, 6, 8]]
    q = torch.ones(2, 256, device="npu")
    cur = m.select_moba_blocks_graph_safe(q, req * 20, req, ids, q, topk=1)
    assert cur.tolist() == [[5], [0]]
