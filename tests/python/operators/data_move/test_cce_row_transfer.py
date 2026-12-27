# SPDX-License-Identifier: Apache-2.0
"""Indexed gather/scatter and zero-padded MoE shards on Ascend 950."""

import pytest
import torch
from sgl_kernel_npu.implementation.cce import HAS_ROW_TRANSFER
from sgl_kernel_npu.implementation.cce.attention import moba as cce_moba
from sgl_kernel_npu.implementation.cce.data_move import row_transfer
from sgl_kernel_npu.implementation.triton.attention.moba import mapped_rows

pytestmark = pytest.mark.skipif(
    not HAS_ROW_TRANSFER, reason="requires cce_row_transfer"
)


@pytest.fixture(autouse=True)
def cpu_factory():
    with torch.device("cpu"):
        yield


def test_mapped_rows_and_scale():
    assert mapped_rows is cce_moba.mapped_rows
    x = torch.arange(4 * 259).float().reshape(4, 1, 259)
    ids = torch.tensor([2, -1, 0, 8], dtype=torch.int32).npu()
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


def test_missing_row_transfer(monkeypatch):
    monkeypatch.setattr(row_transfer, "HAS_ROW_TRANSFER", False)
    with pytest.raises(RuntimeError, match="cce_row_transfer"):
        mapped_rows(torch.ones(2, 4), torch.tensor([0]))


def test_partial_moe_shard():
    x = torch.arange(6).reshape(3, 2)
    expected = torch.zeros(9, 2, dtype=x.dtype)
    expected[3:5] = x[:2]
    torch.testing.assert_close(row_transfer.shard(x.npu(), 3, 2, 3).cpu(), expected)
