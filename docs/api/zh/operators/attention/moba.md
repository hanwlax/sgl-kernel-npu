# MoBA 路由与块稀疏注意力

以下为相互独立的调用示例。模型接入和完整前向见 [SGLang 接入指南](../../../../../contrib/sglang_moba/README.md)。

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

## 数据契约

- `reorder_moba_query(query, num_heads, main_dim=192, tail_dim=64)` 从按段排列的 checkpoint 输出恢复 [T,H,D]。按头切分后用 `pool_moba_query(q, num_heads, group=None)` 对本地头求 FP32 和，经 attention TP 组 all-reduce 后除以全局头数。输出 [T,D]。
- 连续 K 为 [slots,D]、[slots,1,D] 或 [pages,page_size,1,D]。路由支持 FP16、BF16、FP32。用 `moba_num_route_blocks` 计算 ceil(slots / block_size)。调用 `ensure_moba_route_cache(old, k_buffer, num_kv_heads=1, head_dim=D, block_size=4, scratch_rows=1)` 为每层预分配同 dtype 的 [blocks+scratch,D] 缓存，容量足够时原样复用。
- 刷新只处理前 num_tokens 行，默认处理全部。positions 为请求内绝对位置，out_cache_loc 为物理槽，索引均为同设备一维 int32/int64。完成块的路由行是块内 K 的 FP32 均值。eager 对未对齐块尾报错。图内每个请求一行，seq_lens 为 0 时跳过，缺省按正位置判断。至少预留一行 scratch，否则图更新直接返回。PD 重建传有效、互异的完整物理块号。三个接口均原地更新并返回 None。
- `build_moba_page_table(req_to_token, req_indices, max_seq_len)` 每隔 128 token 采样物理槽并除以 128。图内使用 `moba_decode_page_table(..., max_pages=..., num_pages=...)` 和 `moba_decode_route_ids(..., max_blocks=..., num_route_blocks=...)`，容量不含 scratch。页表及路由表输出连续 int32。路由表按物理块编号索引缓存，eager 每请求 [L]，图内 [T,L]。传入宽度须覆盖所需历史。
- 选块输出 [T,topk] int32 **逻辑**块号。先取当前位置所在块，再按点积分数降序选择严格早于当前块的历史块，以 -1 填空。并列顺序未规定。图内 dummy 行仅选块 0，输出由调用方丢弃。eager 按 route_ids 的长度打分，可用 out= 传入预分配的连续结果切片。
- GBSA 需要同 dtype FP16/BF16 Q 和 K，Q 为 [T,H,D]，K=V。传入 int32 [T,512] 块号、int32 [B,P] 页表、int64 [B+1] query 边界和 int32 [B] 完整 KV 长度。SGLang 页同时为 128 和 block_size 的倍数。`moba_kv_cache_pages` 以 page_size=128 建零拷贝视图。封装排序计数，使用右对齐因果、高精度 softmax，返回 [T,H,D]。真实 KV 长度要覆盖 query，图内单 token padding 长度自动钳到 1。
- `moba_request_slices(seq_lens, req_rows, num_real=...)` 从 CPU 元数据生成有效段。`gather_moe_row_shards(shard_out, num_tokens, rank, group)` 对等长行分片补零并 all-reduce，返回全局真实行。

## 后端

更新、重建、表构造、重排、池化及选块使用 Triton。eager 刷新为报告未对齐槽位，在写入前同步校验标志。图内更新和选块不读取设备标量。选块融合物理行读取、FP32 打分及因果掩码，使用 `moba_topk` 绑定直接调用 CANN `aclnnTopk`。默认 topk=512 时，超过 65536 列后按 8192 列分组，一次批量选取，再对候选做一次归并。注意力使用 Triton 排序计数和 [CANN GBSA](generic_block_sparse_attention.md)。需重新构建含 `moba_topk` 的 wheel。
