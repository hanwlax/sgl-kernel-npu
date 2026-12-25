# MoBA routing and block-sparse attention

The calls below illustrate separate entry points. See the [SGLang integration guide](../../../../../contrib/sglang_moba/README.md) for complete examples.

```python
from sgl_kernel_npu.operators.attention import moba

moba.update_moba_route_cache(k_buffer, route_cache, positions, out_cache_loc,
                             block_size=4, num_tokens=None, impl="auto")
moba.update_moba_route_cache_graph_safe(k_buffer, route_cache, positions,
    out_cache_loc, seq_lens=None, block_size=4, num_tokens=None, impl="auto")
moba.rebuild_moba_route_keys(k_buffer, route_cache, route_ids, block_size=4, impl="auto")
ids = moba.select_moba_blocks(q_pooled, positions, route_ids, route_cache,
                              block_size=4, topk=512)
ids = moba.select_moba_blocks_graph_safe(q_pooled, positions, seq_lens,
    route_ids_2d, route_cache, block_size=4, topk=512, max_blocks=None, impl="auto")
out = moba.moba_block_sparse_attention(q, k_buffer, pages, cu_seqlens_q, seq_lens,
    ids, num_kv_heads=1, page_size=256, block_size=4, max_seqlen_q=1,
    softmax_scale=256**-0.5, impl="auto")
```

## Contract

- `reorder_moba_query(query, num_heads, main_dim=192, tail_dim=64)` unpacks all main columns followed by all tail columns into [T,H,D]. After head sharding, `pool_moba_query(q, num_heads, group=None)` sums local heads in FP32, all-reduces across attention TP and divides by the global head count, returning [T,D].
- Contiguous K storage has shape [slots,D], [slots,1,D] or [pages,page_size,1,D]. Routing accepts FP16, BF16 or FP32. `moba_num_route_blocks` returns ceil(slots / block_size). Before capture call `ensure_moba_route_cache(old, k_buffer, num_kv_heads=1, head_dim=D, block_size=4, scratch_rows=1)` per layer to allocate [blocks+scratch,D] with matching dtype. A compatible cache is reused.
- Updates cover the first num_tokens rows or all rows by default. Pass absolute positions and physical slots as 1D int32/int64 tensors on the same device. Completed physical blocks store FP32 means cast back to K dtype. Eager rejects misaligned ends. Graph updates skip rows with zero length, or use positive positions when lengths are omitted. Without at least one scratch row the graph update returns immediately. After PD transfer rebuild distinct complete physical block IDs. All three functions mutate the cache and return None.
- `build_moba_page_table(req_to_token, req_indices, max_seq_len)` samples physical slots every 128 tokens and divides by 128. Use `moba_decode_page_table(..., max_pages=..., num_pages=...)` and `moba_decode_route_ids(..., max_blocks=..., num_route_blocks=...)` with static capacities excluding scratch for graph replay. These tables are contiguous int32. Route IDs map logical blocks to physical rows, [L] for one eager request or [T,L] for decode. Cover the full history.
- Selection returns int32 [T,topk] logical IDs. The current block is followed by strictly earlier blocks in descending dot-product order and -1 padding. Tie order is unspecified. Dummy rows select only 0 and their outputs must be ignored. Eager uses the supplied route table width. An optional out= argument accepts a contiguous output slice.
- GBSA requires matching FP16 or BF16 Q [T,H,D] and shared K=V. Pass distinct valid block IDs in int32 [T,512], int32 pages [B,P], int64 query boundaries [B+1] and int32 total KV lengths [B]. The pool page size must be divisible by 128 and block_size. `moba_kv_cache_pages` views storage with page_size=128. Sorting and counting precede right-aligned causal attention with high precision softmax. Real lengths must cover their query segments. Dummy decode lengths are clamped to one. Output matches Q.
- `moba_request_slices(seq_lens, req_rows, num_real=...)` reads CPU metadata for active ranges. `gather_moe_row_shards(shard_out, num_tokens, rank, group)` zero-fills equal shards and all-reduces to recover the unpadded global rows.

## Backends

Updates, reconstruction, table building, layout, pooling and selection use Triton. Eager updates synchronize validation flags before writing so they can report misaligned slots. Graph updates and selection have no device-to-host reads. Selection fuses indirect loads, FP32 scoring and causal masking, then calls CANN `aclnnTopk` through the `moba_topk` binding. With topk=512, widths above 65536 use one batched selection over 8192-column groups followed by one merge. Attention combines Triton sorting and counting with [CANN GBSA](generic_block_sparse_attention.md). Rebuild the wheel with `moba_topk` enabled.
