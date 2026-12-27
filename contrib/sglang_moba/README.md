# SGLang 接入指南 · Ascend 950 融合算子

适用于已接入上一版 MoBA 和 KDA 的 NPU 后端。算子仓库分支为 `dev-1222-cce`，硬件为 arch 3510。本文按已有接口和模型约定给出迁移步骤。接入方应在实际 SGLang 分支按下列函数名定位调用点。

## 1. 改动范围

| 在现有接入中查找 | 改成 |
| --- | --- |
| `select_moba_blocks`、`select_moba_blocks_graph_safe`、单独的 TopK 和 QSA 排序 | prefill 和 decode 共用 `moba_block_select`，返回的二元组直接交给 `moba_block_sparse_attention` |
| decode 每个 forward 生成和缓存 `(route_ids, pages)` | 只保留 `pages`。选择和 GBSA 共用同一张 128-token 物理页表 |
| extend 逐请求构造路由列并选块 | 一次传入 packed 的 query 边界和每请求 KV 长度。保留原来逐请求的组织方式时，每次传一行页表和 `[0, T]` 边界 |
| `_AscendKDAExtendKernel.extend` 中的 `kda_extend` 或手工归一化、补齐、`chunk_kda_fwd`、截断和状态写回 | 在 K=64、V=128 分支调用 `kda_asymmetric`，直接传 V-first 池 |
| extend 的 `fused_kda_gate` 和 beta sigmoid | 首选传原始 gate、beta、A_log 和 dt_bias。若上游必须共享激活值，可传已激活的 g 和 beta 并省略 A_log 和 dt_bias |

保留投影重排、卷积和输出门、KV 单写、路由缓存刷新、PD 接收端重建、TP 通信、GBSA、KDA decode 和 target verify。保留已有 dense/sparse 选路及图准入规则。对称 KDA 和其他模型继续走各自后端。新入口无需新增环境变量。

MoBA 路由、KDA 头补齐、行搬运和 MXFP8 反量化使用 CCE，请沿用默认参数。已有适配层从 `implementation.triton.attention.moba` 导入的 `mapped_rows` 和 `decode_boundaries` 直接调用 CCE，无需改导入路径。主线 KDA gate、verify 和 QSA 的 Triton 实现继续保留。

按[构建说明](../../docs/build_zh.md#ascend-950-cce-算子)安装全量 wheel 并重启 worker。在 NPU 后端初始化时执行以下检查，避免加载旧 wheel。

```python
import torch
import sgl_kernel_npu
from sgl_kernel_npu.operators.attention import moba, kda_asymmetric

print(sgl_kernel_npu.__file__)
for name in ("cce_moba_block_select", "cce_kda_asymmetric", "cce_moba_route_mean"):
    if not hasattr(torch.ops.npu, name):
        raise RuntimeError(f"missing NPU operator {name}")
```

## 2. MoBA 路径

### 共用输入

- 模型固定 32 个全局 Q 头、一个共享 KV 头、D=256、每块 4 token、TopK=512。Q 为 `[T,H_local,256]`，Q 和 KV 同为 BF16 或 FP16。每个请求的 query 对齐 KV 尾部，`positions[T]` 是请求内从零开始的绝对位置。位置和长度向量必须连续。
- `pages[B,P]` 是 int32 物理页号表。每个有效页在 KV 池中连续且以 128 token 对齐。256-token 的池页拆成两个 128-token 页。每个请求的有效 KV 长度不超过 `128*P`。按逻辑块号 `c` 读取 `route_cache[pages[b,c//32]*32+c%32]`。若物理槽在页内不连续，禁止使用这条路径。
- 继续用 `ensure_moba_route_cache` 在捕获前为每层分配连续的 `[ceil(slots/4)+scratch,256]`，至少一行 scratch。每次写 KV 后刷新已完成的物理块。PD 传输完成或物理地址改变后，先用 `rebuild_moba_route_keys` 恢复历史完整块。PD 重建用的物理块号仍需保留。
- 下例从 KV 写入完成且路由已刷新后开始。所有张量在同一卡。单卡传 `tp_group=None`。多卡传 attention TP 组，各 rank 保持相同的 query 行顺序。用实际全局头数做 FP32 均值。

```python
def routed_attention(q, k_buffer, route_cache, positions, pages, seq_lens,
                     cu_q, max_q, page_size, tp_group, *, decode):
    pooled = moba.pool_moba_query(q, 32, tp_group)
    selection = moba.moba_block_select(
        pooled, positions, pages, seq_lens, route_cache,
        cu_seqlens_q=None if decode else cu_q,
    )
    return moba.moba_block_sparse_attention(
        q, k_buffer, pages, cu_q, seq_lens, selection,
        num_kv_heads=1, page_size=page_size, block_size=4,
        max_seqlen_q=max_q, softmax_scale=0.0625,
    )
```

`selection` 为两个连续 int32 张量，分别是 `ids[1,T,512]` 和 `counts[1,T]`。只在当前块之前的完整块中按 FP32 点积选出最多 511 个，分数相同时优先较小的逻辑块号。加上当前块后按逻辑块号升序排列，有效部分最后一个是当前块，余列填 16777215。禁止再使用首列取当前块、按负数计数或调用 QSA 重排。短序列直接生成可见块。长序列的小批量 decode 可由两个 CCE kernel 完成局部选择与合并，临时列表合计最多 256 KiB。GBSA metadata、注意力计算和 TP all-reduce 各自独立执行。

### Packed prefill / extend

先按原有 CPU 元数据选出真实请求和 query 行，去除尾部 padding，并保留输出还原所需的行映射。下例的 `req_indices`、`seq_lens`、`cu_q` 和输入行必须对应同一请求顺序。无真实请求时沿用原调度流程。保留原有 TP 集合通信参与条件。

```python
# seq_lens 是含 prefix 的 int32[B] 总长度，cu_q 是本次 query 的 int64[B+1] 前缀和。
# max_kv 和 max_q 取自 CPU 调度信息。
pages = moba.build_moba_page_table(req_to_token, req_indices, max_kv)
moba.update_moba_route_cache(k_buffer, route_cache, positions, out_cache_loc)
out = routed_attention(q, k_buffer, route_cache, positions, pages, seq_lens,
                       cu_q, max_q, page_size, tp_group, decode=False)
```

若原接入已经调用路由刷新，去掉示例中重复的刷新。已有按请求切片逻辑也可先保留，等逐请求和 packed 输出对齐后再合批。每次 forward 中仅当请求顺序与物理映射一致时跨层复用页表。

### Decode 与图回放

每个请求一条 query，`B=T`。在捕获前准备固定地址的 int64 边界 `cu_q=[0,1,...,T]` 和路由缓存。按图规格计算 `max_pages=ceil(context_tokens/128)`，`num_pages=slots//128`。要求 `max_pages<=num_pages`。

```python
# 每次 forward 在图内根据本轮请求重建，布局相同的层共用。
pages = moba.moba_decode_page_table(
    req_to_token, req_indices, max_pages=max_pages, num_pages=num_pages,
)
# 每层单独刷新一次。
moba.update_moba_route_cache_graph_safe(
    k_buffer, route_cache, positions, out_cache_loc, seq_lens,
)
out = routed_attention(q, k_buffer, route_cache, positions, pages, seq_lens,
                       cu_q, 1, page_size, tp_group, decode=True)
```

padding 行传 `seq_lens=0`，选择结果只有块 0，丢弃该行输出。回放前原地更新设备位置、长度、物理槽和请求映射。图内不读回设备标量。保留原 dense 变体需要的路由刷新，避免切回 sparse 时丢历史。

## 3. 原生非对称 KDA

在卷积和 Q/K/V 拆分后调用。输入均为 BSND，batch 维固定为 1。q/k 为未归一化 BF16 `[1,T,H,64]`，v 为 BF16 `[1,T,HV,128]`。HV 为 H 的正整数倍。支持从合并投影切出的视图，头和通道两维需要紧密排列。gate 可把最后的 `HV*64` 展成两维。beta 为 `[1,T,HV]`。

```python
out = kda_asymmetric(
    q, k, v, raw_gate.view(1, tokens, hv, 64), beta_logits.view(1, tokens, hv),
    a_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
    ssm_states=temporal, cache_indices=cache_indices, query_start_loc=query_start_loc,
)
```

- 传入 `a_log` 时，内核计算 `g = lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))` 及 beta 的 sigmoid。A_log 含 HV 个元素，dt_bias 含 HV×64 个元素，可以省略偏置。若传现有已激活的 log-decay 和 beta，则同时省略 `a_log`、`dt_bias`。不要重复做归一化或激活。
- `temporal` 为 FP32 或 BF16 的 `[slots,HV,128,64]`，支持槽间有间隔。内核按 64 维对 Q/K 做 L2 归一化，scale=0.125，FP32 递推，末状态写回原槽。输出为 BF16 `[1,T,HV,128]`。用输出继续原有输出门与投影。禁止再 gather、补齐、切片或 scatter 状态。
- `cache_indices[B]` 和 `query_start_loc[B+1]` 是连续的 int32 或 int64 设备向量。边界单调不降，从 0 开始，在 T 结束。有效目的槽必须互异。负槽或越界槽从零状态开始并跳过写回，调度端要丢弃 dummy 输出。空请求保留原状态。
- 仅在需要 prefix 快照时，从 CPU 调度信息计算 `nc=sum((length+63)//64 for length in query_lengths)`，按请求分别向上取整。传 `snapshot_chunks=nc` 后，nc 大于零时接收 `out, entering`。后者为 BF16 `[1,nc,HV,128,64]`，按请求、再按每 64 token 的顺序存储进入该段时的状态。参数必须与实际边界匹配。默认只返回 out。
- 本接口提供输出、池更新和可选的进入状态。需要 W、U、Aqk 等调试中间量时继续使用通用 `chunk_kda_fwd`。新递推与分块矩阵求解的舍入顺序不同，按容差验收。

## 4. 验收与交接

1. 无服务器的接入 agent 可先做静态检查和调用点测试，确认 decode 缓存只存页表、GBSA 接收二元组、KDA 原始门与预激活门互斥，且状态只写回一次。交付改动文件、测试结果和未验证项，实机验收交给操作者。
2. 运行下面的算子用例。检查两个新原生符号均可加载且没有跳过。微基准比较选块至排序计数、已激活 gate 下的完整 extend。旧 MoBA 路由表已预建，计时不含 TP、GBSA 或模型其他层。
3. 模型侧按长度 2047、2048、2049 和长上下文比较 eager、图回放、改变物理页映射后的结果。检查 packed 多请求、历史 prefix、PD 接收、TP 多卡归约、dense 转 sparse 和 dummy 行。KDA 对比一次 prefill 与分段 extend 后的输出和最终状态，再接一轮 decode 或 verify。最后分别记录首 token 和逐 token 延迟、吞吐及峰值显存。

```bash
python3 -m pytest -q --enable-perf=false \
  tests/python/operators/attention/test_moba_block_select.py \
  tests/python/operators/attention/kda/test_kda_asymmetric.py
python3 benchmark/bench_moba_kda.py
```

## 5. 实机验收记录

Ascend 950、CANN 9.2.0、arch 3510 全量 wheel，单卡 eager。9 个测试文件共通过 119 项，其中新增 MoBA 8 项、KDA 7 项。覆盖选块结果、GBSA 消费、图回放、状态写回、门控、分段执行及原有回归。环境中的 cannbot-dsl 为 0.8.5，包声明为 0.8.0，本轮未验证依赖该版本的 DSL 路径。

下表记录同一轮 [微基准](../../benchmark/bench_moba_kda.py) 的 NPU Event 耗时。每项预热 3 次，取 5 组各 10 次调用的组内均值的中位数。MoBA 使用 BF16 路由键，KDA 使用 8 个本地头、已激活门和 FP32 状态池。短任务的计时受主机提交抖动影响，建议部署时复测。

| 场景 | 旧路径 μs | 新路径 μs |
| --- | ---: | ---: |
| MoBA decode，1 行，1024 块 | 322.9 | 54.5 |
| MoBA decode，8 行，4096 块 | 146.2 | 109.0 |
| MoBA decode，1 行，16384 块 | 148.3 | 113.1 |
| MoBA prefill，128 行，4096 块 | 238.0 | 226.1 |
| KDA，16 token | 434.3 | 36.0 |
| KDA，128 token | 407.3 | 86.2 |
| KDA，512 token | 457.7 | 317.7 |
| KDA，2048 token | 1583.3 | 1239.4 |

端到端效果仍需在模型侧验证。特别是长序列 KDA 按 token 递推，MoBA 大批量选块的优化路径针对 BF16 对齐缓存和 1024 至 4096 块范围内的部分形状。不能直接外推更长上下文、不同 TP 规模或整模型吞吐。
