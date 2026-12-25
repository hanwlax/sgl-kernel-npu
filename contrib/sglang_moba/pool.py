# SPDX-License-Identifier: Apache-2.0
"""Optional SGLang adapters for shared K=V and PD prefill CP ownership."""

import torch
from sgl_kernel_npu.implementation.triton.attention.moba import mapped_rows
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
from sglang.srt.runtime_context import get_parallel


class SharedKVNPUMHATokenToKVPool(NPUMHATokenToKVPool):
    shared_kv = True
    layer_shard_enabled = False

    def _create_buffers(self):
        if not self.shared_kv:
            return super()._create_buffers()
        if (
            self.is_modelslim_mxfp8
            or self.use_hnd
            or self.head_num != 1
            or self.v_head_dim != self.head_dim
            or self.dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError(
                "shared MoBA requires unquantized, equal-width NHD single-head KV"
            )
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            storage = torch.zeros(
                (
                    self.layer_num,
                    self.size // self.page_size + 1,
                    self.page_size,
                    1,
                    self.head_dim,
                ),
                dtype=self.store_dtype,
                device=self.device,
            )
            self._hicache_k_buffer = self._hicache_v_buffer = storage
            self.k_buffer_tensor = self.v_buffer_tensor = storage
            self.k_buffer = (
                [layer.view(-1, 1, 1, self.head_dim) for layer in storage]
                if self.use_fia
                else storage
            )
            self.v_buffer = self.k_buffer

    def get_kv_size_bytes(self):
        if not self.shared_kv:
            return super().get_kv_size_bytes()
        return self._hicache_k_buffer.nbytes, 0

    def get_contiguous_buf_infos(self):
        if not self.shared_kv:
            return super().get_contiguous_buf_infos()
        return (
            [x.data_ptr() for x in self.k_buffer],
            [x.nbytes for x in self.k_buffer],
            [
                x[0].nbytes * (self.page_size if self.use_fia else 1)
                for x in self.k_buffer
            ],
        )

    def get_kv_layer_ids(self):
        """Compact indices for HybridLinearKVPool to translate to global IDs."""
        ids = list(range(self.start_layer, self.start_layer + self.layer_num))
        return ids if self.shared_kv else ids * 2

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        layer_id_override=None,
        dcp_kv_mask=None,
    ):
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        if not self.start_layer <= layer_id < self.start_layer + self.layer_num:
            if self.layer_shard_enabled:
                return
            raise IndexError("layer outside MoBA pool")
        if not self.shared_kv:
            return super().set_kv_buffer(
                layer,
                loc_info,
                cache_k,
                cache_v,
                k_scale,
                v_scale,
                layer_id_override=layer_id,
                dcp_kv_mask=dcp_kv_mask,
            )
        if dcp_kv_mask is not None:
            raise ValueError("DCP masked writes are unsupported for shared MoBA")
        loc, _, _ = unwrap_write_loc(loc_info)
        if cache_k.numel() != loc.numel() * self.head_dim:
            raise ValueError("MoBA write rows must match the physical slot count")
        if not loc.numel():
            return
        buffer = (
            self.k_buffer[layer_id - self.start_layer]
            .view(self.dtype)
            .view(-1, self.head_dim)
        )
        mapped_rows(
            cache_k.reshape(-1, self.head_dim),
            loc.flatten(),
            buffer,
            k_scale if cache_k.dtype != self.dtype else None,
        )

    def _move_kv_cache_impl(self, tgt_loc, src_loc):
        # The model owns the per-layer routing keys. A bare pool move would
        # leave stale means for partially overwritten destination blocks.
        raise RuntimeError("MoBA row moves require synchronized route reconstruction")


class LayerSplitNPUMoBATokenToKVPool(SharedKVNPUMHATokenToKVPool):
    layer_shard_enabled = True

    def __init__(
        self, *, layer_num, layer_shard_rank, layer_shard_size, shared_kv, **kwargs
    ):
        if not (
            0 <= layer_shard_rank < layer_shard_size
            and 1 < layer_shard_size <= layer_num
        ):
            raise ValueError("each CP rank must own at least one compact MoBA layer")
        self.shared_kv = shared_kv
        self.layer_shard_size = layer_shard_size
        self.layer_shard_rank = layer_shard_rank
        self.total_moba_layers = layer_num
        start, end = get_layer_shard_range(
            layer_shard_rank, layer_shard_size, layer_num
        )
        self.layer_shard_start = start
        super().__init__(
            layer_num=end - start, start_layer=start, end_layer=end - 1, **kwargs
        )

    def _create_buffers(self):
        super()._create_buffers()
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.remote_key_buffer = torch.empty_like(self.k_buffer[0])

    def get_kv_size_bytes(self):
        k, v = super().get_kv_size_bytes()
        return k + self.remote_key_buffer.nbytes, v

    def gather_key_buffer(self, layer_id, prefix_bound, loc, key):
        owner = get_layer_owner(layer_id, self.layer_shard_size, self.total_moba_layers)
        local = owner == self.layer_shard_rank
        buffer = self.get_key_buffer(layer_id) if local else self.remote_key_buffer
        rows = buffer.view(-1, self.head_dim)
        if not 0 <= prefix_bound <= rows.size(0):
            raise ValueError("prefix_bound exceeds the physical buffer")
        if prefix_bound:
            group = get_parallel().attn_cp_group
            torch.distributed.broadcast(
                rows[:prefix_bound], src=group.ranks[owner], group=group.device_group
            )
        if not local:
            mapped_rows(key.reshape(-1, self.head_dim), loc.flatten(), rows)
        return rows
