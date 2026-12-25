"""Run in the target SGLang environment with pytest from this directory."""

from types import SimpleNamespace
from unittest.mock import Mock

import policy
import pytest
import torch


def test_graph_policy():
    assert policy.moba_graph_variants("dense", 8192) is None
    assert policy.moba_graph_variants("auto", 2048) is None
    with pytest.raises(ValueError):
        policy.moba_graph_variants("invalid", 4096)
    variants = policy.moba_graph_variants("auto", 2049)
    assert variants.capture_labels == ("dense", "sparse")
    forced = policy.moba_graph_variants("sparse", 512)
    for length, expected in [(2048, "dense"), (2049, "sparse"), (None, "sparse")]:
        batch = SimpleNamespace(
            seq_lens_cpu=None if length is None else torch.tensor([1, length])
        )
        assert variants.select(batch) == expected and forced.select(batch) == "sparse"
        for context, pd in [(2048, False), (8192, True), (8192, False)]:
            assert policy.can_run_decode_cuda_graph(
                batch, mode="auto", context_length=context, pd_decode=pd
            ) == (expected == "dense" or (context > 2048 and not pd))
        assert not policy.can_run_decode_cuda_graph(
            batch, mode="sparse", context_length=8192, pd_decode=True
        )


def test_capacity():
    size = policy.lexus25_shared_kv_bytes_per_token(
        num_kv_heads=1, head_dim=256, num_layers=8, element_size=2
    )
    assert size == 4096 and size * 10485760 == 42949672960
    assert (
        policy.layer_split_bytes_per_token(
            num_layers=8, cp_size=3, head_dim=256, element_size=2, shared_kv=False
        )
        == 7 * 512
    )


def test_pool_eligibility(monkeypatch):
    import sglang.srt.configs.model_config as config
    import sglang.srt.environ as env
    import sglang.srt.runtime_context as ctx
    from sglang.srt import utils

    args = {
        "model_config": SimpleNamespace(hf_config="flash", num_key_value_heads=1),
        "kv_cache_dtype": torch.bfloat16,
        "is_draft_worker": False,
        "modelslim_cache_layout": None,
        "kv_shard_rank": None,
    }
    flags = {
        "npu": True,
        "hnd": False,
        "staging": False,
        "enable_hierarchical_cache": False,
        "enable_unified_memory": False,
        "disaggregation_mode": "decode",
        "disaggregation_transfer_backend": "ascend",
        "attn_dcp_size": 1,
        "speculative_algorithm": None,
    }
    monkeypatch.setattr(
        config, "is_lexus25_flash", lambda x: x == "flash", raising=False
    )
    monkeypatch.setattr(utils, "is_npu", lambda: flags["npu"])
    for name in ("get_memory", "get_disagg", "get_spec", "get_parallel"):
        monkeypatch.setattr(ctx, name, lambda: SimpleNamespace(**flags))
    monkeypatch.setattr(
        env,
        "envs",
        SimpleNamespace(
            SGLANG_USE_HND_KVCACHE=SimpleNamespace(get=lambda: flags["hnd"]),
            SGLANG_DISAGG_STAGING_BUFFER=SimpleNamespace(get=lambda: flags["staging"]),
        ),
    )
    assert policy.use_lexus25_shared_kv_pool(**args)
    for name, value in {
        "kv_cache_dtype": torch.uint8,
        "is_draft_worker": True,
        "kv_shard_rank": 0,
        "modelslim_cache_layout": "mx",
        "model_config": SimpleNamespace(hf_config="flash", num_key_value_heads=2),
    }.items():
        assert not policy.use_lexus25_shared_kv_pool(**{**args, name: value})
    for name, value in {
        "npu": False,
        "hnd": True,
        "staging": True,
        "enable_hierarchical_cache": True,
        "enable_unified_memory": True,
        "disaggregation_transfer_backend": "mooncake",
        "attn_dcp_size": 2,
        "speculative_algorithm": "EAGLE",
    }.items():
        old = flags[name]
        flags[name] = value
        assert not policy.use_lexus25_shared_kv_pool(**args)
        flags[name] = old


def _pool_args():
    return {
        "size": 256,
        "page_size": 128,
        "dtype": torch.bfloat16,
        "head_num": 1,
        "head_dim": 256,
        "device": "npu",
        "enable_memory_saver": False,
    }


@pytest.mark.parametrize("fia", [True, False])
def test_shared_pool(monkeypatch, fia):
    import pool

    monkeypatch.setenv("ASCEND_USE_FIA", "True" if fia else "False")
    p = pool.SharedKVNPUMHATokenToKVPool(layer_num=2, **_pool_args())
    assert p.k_buffer[0].shape == ((384, 1, 1, 256) if fia else (3, 128, 1, 256))
    assert p.get_value_buffer(1).data_ptr() == p.get_key_buffer(1).data_ptr()
    assert p.get_kv_size_bytes() == (2 * 384 * 512, 0)
    ptrs, lens, items = p.get_contiguous_buf_infos()
    assert len(ptrs) == 2 and items == [128 * 512] * 2 and lens == [384 * 512] * 2
    key = torch.randn(3, 1, 256, device="npu")
    loc = torch.tensor([7, 1, 5], device="npu")
    p.set_kv_buffer(None, loc, key, None, k_scale=2.0, layer_id_override=0)
    torch.testing.assert_close(
        p.get_value_buffer(0).view(-1, 1, 256).index_select(0, loc).cpu(),
        (key.cpu() / 2).bfloat16(),
    )


@pytest.mark.parametrize("shared", [True, False])
def test_cp_pool(monkeypatch, shared):
    import pool

    p = pool.LayerSplitNPUMoBATokenToKVPool(
        layer_num=5,
        layer_shard_rank=1,
        layer_shard_size=2,
        shared_kv=shared,
        **_pool_args(),
    )
    assert p.get_kv_layer_ids() == [3, 4] * (1 if shared else 2)
    assert p.get_kv_size_bytes() == (3 * 384 * 512, 0 if shared else 2 * 384 * 512)
    loc = torch.tensor([7, 1], device="npu")
    key = torch.randn(2, 1, 256, device="npu", dtype=torch.bfloat16)
    p.set_kv_buffer(None, loc, key, key, layer_id_override=0)
    assert not p.k_buffer[0].cpu().count_nonzero()
    group = SimpleNamespace(ranks=[7, 8], device_group=object())
    monkeypatch.setattr(
        pool, "get_parallel", lambda: SimpleNamespace(attn_cp_group=group)
    )
    broadcast = Mock()
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    remote = p.gather_key_buffer(0, 1, loc, key)
    assert broadcast.call_args.kwargs == {"src": 7, "group": group.device_group}
    assert remote.data_ptr() == p.remote_key_buffer.data_ptr()
    torch.testing.assert_close(remote.index_select(0, loc).cpu(), key[:, 0].cpu())


def test_packed_pd_and_decode():
    from forward import decode_sparse, decode_tables, eager_sparse

    torch.manual_seed(123)
    kv = torch.randn(2, 256, 1, 256, dtype=torch.bfloat16, device="npu")
    q = torch.randn(5, 32, 256, device="npu", dtype=kv.dtype)
    cache = kv.new_full((129, 256), -1)
    table = torch.arange(512, dtype=torch.int32, device="npu").view(2, 256)
    requests = torch.tensor([1, -1, 0], device="npu")
    pos = torch.tensor([7, 8, 3, 5, 3], device="npu")
    slots = torch.tensor([263, 264, -1, 5, 99999], device="npu")
    out = eager_sparse(
        q,
        kv,
        cache,
        positions=pos,
        out_cache_loc=slots,
        req_to_token=table,
        req_indices=requests,
        seq_lens_cpu=[9, 0, 6],
        req_rows=[2, 1, 1],
        num_real=4,
        num_heads=32,
        page_size=256,
        softmax_scale=1 / 16,
        restore_routes=True,
    )
    assert not out[2::2].cpu().count_nonzero()
    for i, request, length in [(0, 1, 8), (1, 1, 9), (3, 0, 6)]:
        x = kv[request, :length, 0].cpu().float()
        ref = (q[i].cpu().float() @ x.T / 16).softmax(-1) @ x
        torch.testing.assert_close(out[i].cpu().float(), ref, atol=0.02, rtol=0.02)
    tables = decode_tables(table, requests, context_length=256, k_buffer=kv)
    single = decode_sparse(
        q[1:4],
        kv,
        cache,
        tables=tables,
        positions=pos[1:4],
        out_cache_loc=slots[1:4],
        seq_lens=torch.tensor([9, 0, 6], dtype=torch.int32, device="npu"),
        num_heads=32,
        page_size=256,
        softmax_scale=1 / 16,
    )
    torch.testing.assert_close(
        single[::2].cpu(), out[1:4:2].cpu(), atol=0.02, rtol=0.02
    )
