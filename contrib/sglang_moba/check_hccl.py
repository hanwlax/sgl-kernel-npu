"""Run with torchrun --standalone --nproc-per-node=2 check_hccl.py."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pool
import torch
import torch.distributed as dist
from sgl_kernel_npu.operators.attention import gather_moe_row_shards, pool_moba_query


class Group:
    ranks = (0, 1)
    world_size = 2

    def __init__(self):
        self.device_group = dist.group.WORLD

    def all_reduce(self, x):
        dist.all_reduce(x)
        return x


def check():
    rank = dist.get_rank()
    group = Group()
    shard = torch.arange(2, device="npu", dtype=torch.float32) + 2 * rank
    rows = gather_moe_row_shards(shard, 3, rank, group)
    torch.testing.assert_close(rows.cpu(), torch.arange(3, dtype=torch.float32))
    q = torch.full((3, 2, 256), rank + 1, device="npu", dtype=torch.bfloat16)
    torch.testing.assert_close(
        pool_moba_query(q, 4, group).cpu(), torch.full((3, 256), 1.5)
    )
    p = pool.LayerSplitNPUMoBATokenToKVPool(
        size=256,
        page_size=128,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=256,
        device="npu",
        enable_memory_saver=False,
        layer_num=2,
        layer_shard_rank=rank,
        layer_shard_size=2,
        shared_kv=True,
    )
    with patch.object(
        pool, "get_parallel", return_value=SimpleNamespace(attn_cp_group=group)
    ):
        for layer in range(2):
            loc = torch.tensor([0, 1, 2], device="npu")
            values = torch.full((3, 1, 256), layer + 4, device="npu", dtype=p.dtype)
            p.set_kv_buffer(None, loc, values, values, layer_id_override=layer)
            result = p.gather_key_buffer(layer, 2, loc[2:], values[2:])
            torch.testing.assert_close(result[:3].cpu(), values[:, 0].cpu())
    print(f"Rank {rank} passed HCCL row reduction, query pooling and prefix broadcast.")


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        check()
    finally:
        dist.destroy_process_group()
