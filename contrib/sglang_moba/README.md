# SGLang 接入指南 · MoBA 与非对称 KDA

适用目标为 Ascend 上使用单 KV 头、K=V 的 MoBA 和 K=64、V=128 的 KDA 混合模型。文中 Lexus 名称沿用脱敏规格，接入时应映射到目标仓库的真实配置和模型类。

## 1. 接入分工与代码边界

**给接入 Agent**　使用 `dev-1222` 的源码和第 2～5 节完成 SGLang 侧改动。接入环境无法连接验证服务器，无需 SSH、安装 NPU wheel 或启动模型。先定位目标分支中的同名类和函数，按模型类型和设备限制启用范围，保留其它模型的原路径。完成后按第 6 节交接给人工验证人员。

**给人工验证人员**　按第 7 节在目标容器内构建、安装、运行测试并验收模型。此前验证过的 `dbd0041f` 是合并前的基线。合并提交 `ac5a7ce6` 引入了远端的 KDA 对角线与门控精度修复，并固定了 MoBA 的 GBSA 后端。验收这个版本需要重新构建 wheel。仅看包版本号或文件名无法区分内核源码改动。

### 调用入口

在 SGLang 的 NPU 路径内导入这些接口。没有 NPU 的环境可以直接查看[路由](../../docs/api/zh/operators/attention/moba.md)、[KDA](../../docs/api/zh/operators/attention/kda/kda_extend.md) 和 [MXFP8](../../docs/api/zh/operators/quant/dequant_mxfp8_weight.md) 的参数契约。避免在跨设备共用模块顶层加载 NPU 扩展。

```python
from sgl_kernel_npu.operators.attention import moba
from sgl_kernel_npu.operators.attention.kda import (
    chunk_kda_fwd, fused_kda_gate, kda_extend, kda_target_verify,
)
from sgl_kernel_npu.operators.quant import dequant_mxfp8_weight
```

本批新增算子无 torch_native 后端或回退。路由、布局、KV 写入、状态搬运和 MXFP8 解量化使用 Triton，KDA prefill 使用 AscendC，TopK 和 GBSA 使用 CANN。模型侧传入 NPU 张量。保持最后一维连续，提前在 CPU 生成 eager 请求边界并复用。eager 刷新会同步校验物理块尾，图内使用 graph_safe 入口。

`moba_block_sparse_attention` 显式选择 Triton 排序和 CANN GBSA，`kda_extend` 显式选择 AscendC prefill。通用接口 `generic_block_sparse_attention` 和 `chunk_kda_fwd` 在 `impl="auto"` 下分别读取 `SGL_KERNEL_NPU_GBSA_PRECISION` 和 `SGL_KERNEL_NPU_KDA_PRECISION`。直接使用后者接入时传 `impl="ascendc"`。生产路径不要设置通用 GBSA 的 FP32 对照模式。

本目录随源码提供，**不在 wheel 内**。把下列模块放入 SGLang 的 NPU 后端子包并按所在位置调整导入，或直接将相应函数并入目标文件。内核包无需导入 SGLang。

| 文件 | SGLang 侧落点及责任 |
| --- | --- |
| [forward.py](forward.py) | 模型 MoBA 层。提供可运行的 packed eager、PD 重建、decode 固定表和稀疏前向。调用前 KV 已写入 |
| [policy.py](policy.py) | 图变体工厂、模型图准入钩子、KV 资格和容量计算。先在 `configs/model_config.py` 提供模型判别函数 `is_lexus25_flash` |
| [pool.py](pool.py) | NPU 池工厂。两个子类依赖 SGLang 的 `NPUMHATokenToKVPool`、`unwrap_write_loc` 和 CP 层分片工具 |
| [test_adapters.py](test_adapters.py) 及 [check_hccl.py](check_hccl.py) | 单卡接口测试和双卡通信检查。原目录可直接运行 |

建议先接通单卡 eager 和 KDA，再接入 decode 图、TP/EP，最后做 PD 与 CP。迁移示例时同步调整测试导入。`test_adapters.py` 默认加载本目录的适配模块，其中资格判断使用模拟配置。验收实际模型还需跑 SGLang 侧的调用链。

## 2. 模型配置与选路

从模型配置读取 block 大小、头数和维度。此版本 GBSA 排序入口固定 512 列。默认 block 为 4，窗口为 2048 token。服务配置和图解析应共用 `policy.moba_graph_variants(mode, context_length, block_size=4, topk=512)`，只对目标模型的 NPU 后端生效。模式由 `SGLANG_LEXUS25_FLASH_MOBA_SPARSE` 提供，默认 `auto`，拒绝其它值。

| 模式 | 图工厂返回 | 执行规则 |
| --- | --- | --- |
| dense | None | 普通 RadixAttention，不维护路由 |
| auto，服务上下文不超过窗口 | None | 走 dense |
| auto，服务上下文超过窗口 | dense、sparse 顺序捕获 | 批内最大 KV 长度不超过窗口时走 dense，超过时走 sparse，两条路径均刷新路由 |
| sparse | 只捕获 sparse | 强制稀疏 |

- 对可能使用稀疏路径的服务，在模型 override 中默认选择 128 token 页，校验页大小为 128 和 block 大小的公倍数。KV 池总槽数按 128 对齐，容量至少覆盖服务上下文。要求 Q 和 KV 同为 FP16 或 BF16。禁止量化 KV、HiCache、unified、HND、未适配的 speculative、DWDP、layernorm-SP 和会移动 KV 而不处理路由的复用路径。EP A2A 需校验通信后端。CP 仅开放已适配的 prefill 路径。
- 在图参数解析前，当工厂返回非空时，设 `cuda_graph_backend_prefill=Backend.DISABLED`，保留 decode 图。将工厂接到 `layers/attention/graph_variants.py`。只读 CPU 长度镜像，缺失时选择 sparse。idle rank 检查原始 forward mode，跳过实际写入和稀疏计算。图捕获时按所捕获的 variant 分支，不查设备长度。
- 模型的 `can_run_decode_cuda_graph` 委托给同名 policy 函数。在 decode runner 和 `dp_attn._local_decode_cuda_graph_vote` 两处使用该钩子，DP 各 rank 对准入结果做 MIN 归约。PD decode 需要 sparse 时回退 eager，普通 decode 超出已捕获范围时也回退。
- 在 `base_runner._warmup` 的 NPU 分支调用模型的 `prepare_before_cuda_graph_capture(model_runner)`。按层分配 route cache，先预热 Triton、GBSA 及通信，再捕获。图回放期间保持 cache、请求表和输入缓冲区地址稳定。

```python
# 每个 MoBA 层独立执行，k_buffer 来自该层 get_key_buffer。
self.route_cache = moba.ensure_moba_route_cache(
    getattr(self, "route_cache", None), k_buffer,
    num_kv_heads=1, head_dim=self.head_dim, block_size=self.block_size,
    scratch_rows=max(1, max_running_requests * decode_num_tokens_per_req),
)
```

cache 复用不会清空历史。物理 slot 映射改变后，必须在选择前重建受影响的完整块。不能仅清零后继续按旧表打分。容量规划为每层额外预留 `(ceil(slots / block_size) + scratch_rows) * D * element_size` 字节。默认 8 层合计每 token 约 1024 B 路由存储，另计 scratch。

## 3. MoBA 每层调用

1. checkpoint 投影输出布局为所有头的 main 后接所有头的 tail。先 `q = moba.reorder_moba_query(projected, num_heads, main_dim=192, tail_dim=64)`，再按头切 TP。已按两段独立分片的投影传本地头数。K 为 `[T,1,256]`，同时充当 V。
2. 用目标层的 KVWriteLoc 执行一次池写入。extend 通过 `padded_extend_real_tokens` 获取真实行数，结合 `real_rows_scope` 裁切 loc 与 K，排除 dummy。decode padding 使用池约定的合法 dummy slot。取 `k_buffer = pool.get_key_buffer(layer_id)`。dense 后端若已负责写入，直接在写入完成后刷新 route cache，避免二次写入。
3. 稀疏路径调用下列适配函数。它们已包含刷新，禁止重复刷新。传入的 `tp_group` 是 attention TP 组，`num_heads` 为全局头数 32，先归约 FP32 头和再取平均。无需 TP 时传 None。

```python
# extend 传每个请求本次 query 行数，decode 传 [1] * batch_size。
out = eager_sparse(
    q, k_buffer, self.route_cache, positions=positions,
    out_cache_loc=out_cache_loc, req_to_token=req_to_token,
    req_indices=req_pool_indices, seq_lens_cpu=seq_lens_cpu,
    req_rows=req_rows, num_real=num_real, num_heads=self.num_heads,
    page_size=pool.page_size, softmax_scale=self.scaling,
    tp_group=attn_tp_group, block_size=self.block_size,
    restore_routes=is_pd_decode,
)
```

`seq_lens_cpu` 为含 prefix 的实际 KV 长度。每段 query 对应右对齐的最后若干 token。输出按原始行号 scatter，dummy 与尾部 padding 为零。PD 收到 KV 后，在接收端按当前物理槽号重建历史块。只有确认后续没有 slot 复用时才能跳过重建。

```python
# 每个 forward 在图内生成一次表，只在物理布局一致的层之间复用。
tables = decode_tables(
    req_to_token, req_pool_indices, context_length=served_context,
    k_buffer=k_buffer, block_size=self.block_size,
)
out = decode_sparse(
    q, k_buffer, self.route_cache, tables=tables, positions=positions,
    out_cache_loc=out_cache_loc, seq_lens=seq_lens, num_heads=self.num_heads,
    page_size=pool.page_size, softmax_scale=self.scaling,
    tp_group=attn_tp_group, block_size=self.block_size,
)
```

decode 图每请求一行，`seq_lens` 为设备 int32，padding 用 0，丢弃相应输出。回放前原地刷新请求索引、请求表、位置、槽号和长度。dense 变体若要维护路由，单独调用 `update_moba_route_cache_graph_safe`，eager dense 则用 `update_moba_route_cache` 并裁出活跃行。图内禁止首次分配持久缓存、读设备标量或按布尔掩码压缩行。

物理路由行号为 `slot // 4`，物理页号为 `slot // 128`，SGLang 的 256 页拆为两个连续内核页。选择器返回逻辑块号，当前块占首列，其余为最多 511 个历史块和 -1。封装内部完成排序、计数、metadata 与 GBSA。不要再排序或把物理编号传给 GBSA。详见 [MoBA API](../../docs/api/zh/operators/attention/moba.md)。

## 4. KDA 与 MoE

在 `hardware_backend/npu/attention/ascend_kda_backend.py` 中，现有 `_AscendKDAExtendKernel.extend` 若已实现归一化和状态读写，可继续调用 `chunk_kda_fwd`，保留 `scale=64**-0.5` 和 `state_v_first=True`。删除模型侧手工补齐。若希望下沉整段逻辑，直接用下列调用替换 extend 内的归一化、状态 gather、kernel 和 scatter。

```python
# 输入 g 已激活，beta 已经 sigmoid，q/k 尚未做 L2 归一化。
return kda_extend(
    q, k, v, g, beta, ssm_states=ssm_states, cache_indices=cache_indices,
    query_start_loc=query_start_loc,
    return_intermediate_states=return_intermediate_states,
)
```

- 在门控调用点用 `fused_kda_gate(raw_gate, A_log, 64, gate_bias=dt_bias, lower_bound=-5.0)`，由 NPU 激活算子计算 FP32 sigmoid beta。只激活一次。KDA q/k/v 使用 BF16，`temporal=[slots,H_local,128,64]` 默认 FP32，BF16 池每步写回有舍入。负槽仅占位，合法目的槽必须互异。卷积窗口 4，状态保留 3 行，Q/K/V 通道按 `[4096,4096,8192]` 分组切 TP。缓存与输入同 dtype 的转置连续卷积权重。
- decode 与 verify 保持原始 K=64、V=128。verify 传 `gates_are_preactivated=True`、源池与快照池、对应槽号和步数。输出门归一化宽度为 128。
- EP A2A 的各 rank 取等长行 shard，最后一片补零。用 `moba.gather_moe_row_shards(shard_out, num_tokens, rank, group)` 汇聚。开启 CP/TP 组共享时选 TP 组，否则选 attention TP 组，rank 使用组内编号。

## 5. KV 池、PD 和模型层改动

- 先用 `policy.use_lexus25_shared_kv_pool` 决定资格。单头、K=V、FP16/BF16、非草稿、无 ModelSlim、KV shard、HND、HiCache 或推测解码。PD 还要求 Ascend 传输、无 unified、DCP 和 staging。池工厂与容量计算共享同一判定。普通情况选 `SharedKVNPUMHATokenToKVPool`，不满足时回退普通 MHA 池。8 层共享 KV 为 4096 B/token，另计路由和 KDA。
- CP 层分片仅用于 Ascend PD prefill、interleave、`1 < cp_size <= num_moba_layers`，排除 KV sharding、HiCache、unified 和 HND。用 `LayerSplitNPUMoBATokenToKVPool` 及 `layer_split_bytes_per_token`。传入紧凑层数与 rank，构造器自行确定起止层。模型关闭常规 MoBA 路由和 GBSA，通过子池的 `gather_key_buffer(compact_layer_id, prefix_bound, loc, key)` 获取供参考 attention 使用的行。prefix_bound 是物理行上界，owner 保留持久 KV，其余 rank 复用一份临时 K。
- HybridLinearKVPool 将 `full_kv_pool.get_kv_layer_ids()` 的每个紧凑编号映射为全局层号，保持与 `get_contiguous_buf_infos()` 一一对应。支持分片时只列属主层，共享模式每层一项，双份存储按 K 全部在前、V 全部在后排列。
- PD 两端检查 `getattr(pool, "full_kv_pool", pool).shared_kv`（普通池用 `getattr(..., "shared_kv", False)`），约定共享 layout 名 `lexus25_shared_kv`。在 CommonKVManager 校验 layout、层号和每项长度，布局不同立即拒绝。Ascend/Mooncake 的 shared 或 layer split 路径按层 ID 做 flat 传输，只传已声明项，scratch 和 route cache 不传。禁止未经路由同步的行搬移、前缀复制和多模态文档复用，配置期拦截，池内另有行搬移保护。
- SGLang 需要自行注册模型、文本配置、processor、parser 和 PP residual bank，透传独立 head_v_dim。权重加载分别映射 gate/up、Q/K/V conv、专家 w1/w2/w3，NPU 保留 weight_packed，未消费的量化后缀要报错。专家分组由配置读取。MXFP8 识别 `mxfp8` 和 `mxfp8-quantized`，支持 group/32 或 token 输入策略。NPU 的 compressed-tensors scheme 使用 force_dequant，将原始 uint8 scale 传给 `dequant_mxfp8_weight`，再交给 NPU 线性层消费 BF16 权重。确认新权重已注册后再释放旧副本。

## 6. 接入 Agent 的离线检查与交接

在 SGLang 仓库根目录检查本次改动。下例会检查相对 HEAD 已改动的受跟踪文件和新增的未忽略 Python 文件，不会导入 torch 或访问设备。

```bash
git diff --check HEAD
python3 - <<'PY'
from pathlib import Path
import subprocess

def files(*args):
    data = subprocess.check_output(["git", *args, "-z"])
    return {Path(name.decode()) for name in data.split(b"\0") if name}

paths = files("diff", "--name-only", "--diff-filter=ACMR", "HEAD")
paths |= files("ls-files", "--others", "--exclude-standard")
for path in sorted(paths):
    if path.suffix == ".py" and path.is_file():
        compile(path.read_bytes(), str(path), "exec")
        print("OK", path)
PY
```

交付时附上以下信息，未上机的项目标为「待人工验证」。

- 两个仓库的分支和提交号、改动文件、模型注册名及配置字段映射。记录离线检查结果和未覆盖的分支。
- 给出目标 SGLang 分支可直接执行的启动命令和请求脚本，用变量表示模型路径和端口。注明 TP、EP、CP、页大小、上下文上限、模式、采样参数和期望走到的后端。
- 列出可观察的日志位置，覆盖图捕获与回放、dense/sparse 选路、KV 池类型、PD 重建及异常回退。不要在图捕获中读回设备张量打印日志。

## 7. 人工上机验证

### 构建与核对安装

使用交接的两个提交，在运行 SGLang 的容器中加载匹配的 CANN 开发环境。以下为 Ascend 950 的命令，在内核仓库根目录执行。先保存需要保留的旧 wheel，构建脚本会清理输出目录里的同名包。保留第三方依赖，CANN 9.2.0 通过 wheel 提供 GBSA，9.3.0 使用系统 `cann_ops_transformer`。详见[构建指南](../../docs/build_zh.md)。

```bash
set -e
git rev-parse HEAD
python3 setup.py --make-clean --arch-version 3510 --ops all --artifact wheel --overlap-native -j 48
sha256sum output/sgl_kernel_npu-*.whl
python3 -m pip install --no-index --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
```

重启使用旧动态库的 worker。在新进程中检查实际加载位置。不要把内核仓库的 Python 源码目录加入 `PYTHONPATH`。

```bash
python3 - <<'PY'
import json
from pathlib import Path
from importlib.metadata import distribution
from zipfile import ZipFile
import sgl_kernel_npu
import torch
from sgl_kernel_npu.operators.attention import moba
from sgl_kernel_npu.operators.attention.kda import kda_extend, store_kda_state_
from sgl_kernel_npu.operators.quant import dequant_mxfp8_weight

root = Path(sgl_kernel_npu.__file__).resolve().parent
assert root == Path(distribution("sgl-kernel-npu").locate_file("sgl_kernel_npu")).resolve()
wheel, = Path("output").glob("sgl_kernel_npu-*.whl")
with ZipFile(wheel) as archive:
    for name in ("_build_manifest.json", "lib/libsgl_kernel_npu.so", "operators/attention/moba.py"):
        assert (root / name).read_bytes() == archive.read("sgl_kernel_npu/" + name), name
manifest = json.loads((root / "_build_manifest.json").read_text())
assert manifest["arch_version"] == "3510" and manifest["selection_kind"] == "all"
assert {"moba_topk", "chunk_kda_fwd"} <= set(manifest["operators"])
assert hasattr(torch.ops.npu, "moba_topk") and hasattr(torch.ops.npu, "chunk_kda_fwd")
print(root, manifest["cann_version"], len(manifest["operators"]))
print([item["name"] for item in manifest["third_party"]])
PY
```

### 单卡、双卡及模型验收

先确认 SGLang 可从目标工作区导入，单卡和双卡命令分别选择空闲设备。下列命令从内核仓库根目录运行。精度对照只用于测试。单独执行精度回归时由测试夹具关闭 HF32。

```bash
python3 -c 'import sglang; print(sglang.__file__)'
export SGL_KERNEL_NPU_KDA_PRECISION=fast
export SGL_KERNEL_NPU_GBSA_PRECISION=fast
python3 -m pytest -q tests/python/operators/attention/test_moba.py \
  tests/python/operators/attention/kda/test_asymmetric_kda.py \
  tests/python/operators/quant/test_dequant_mxfp8_weight.py \
  contrib/sglang_moba/test_adapters.py
python3 -m pytest -q -o addopts= --enable-perf=false \
  tests/python/operators/attention/kda/test_chunk_kda_fwd.py \
  tests/python/operators/attention/test_qsa_sort_count_groups.py
python3 -m pytest -q tests/python/operators/attention/test_kda_gbsa_precision.py
python3 contrib/sglang_moba/bench_select.py
# 在两个可用设备上执行
torchrun --standalone --nproc-per-node=2 contrib/sglang_moba/check_hccl.py
```

使用接入 Agent 交付的启动命令和请求脚本，固定 checkpoint、输入 token 和采样参数。每次改变环境变量后重启服务。

| 场景 | 预期结果 |
| --- | --- |
| 短上下文分别强制 dense、sparse | 两条路径的输出在模型精度容差内一致，记录误差和首个分歧位置 |
| auto，服务上限大于 2048，连续解码跨过 2048→2049 | 从 dense 切到 sparse，已完成的历史块可被选中，当前块始终在首列 |
| 长上下文和混合 padding | 对照所选逻辑块和有效行输出，图回放与 eager 一致，dummy 行不覆盖真实槽位 |
| KDA 多请求 prefill 后 decode | V-first 状态保留原始 K=64，负槽不写回，合法槽 0 可正常更新 |
| DP、TP、EP 和 PD | 各 rank 对图准入达成一致，分片汇聚正确，PD 换页后按新物理槽重建，布局不一致时拒绝传输 |

回传两端提交号、wheel SHA256、实际模块路径、启动参数、用例通过数及跳过原因。失败时附上最小输入形状、执行模式、日志和首个异常堆栈。没有模型或多机环境的场景单独标记为未验证。

### 合并前实测基线

`dbd0041f` 的完整 wheel 在原验证环境中通过 43 项新增测试、38 项常规回归、9 项附加检查及双卡 HCCL。该结果未覆盖合并后的精度回归和真实模型端到端推理。环境中 `cannbot-dsl` 为 0.8.5，CANN 9.2.0 的依赖配置要求 0.8.0。若启用相关 DSL 后端，需另行核实兼容性。

Ascend 950 DT，CANN 9.2.0，torch_npu 2.13.0，Triton Ascend 3.6.0.post3。下表只统计 `select_moba_blocks_graph_safe`，8 行、D=256、topk=512、FP32 pooled query、BF16 route cache，各行均使用连续物理块号。预热后用 NPU Event 计量 30 次图回放的平均耗时。实际服务的随机页映射、批量和 TP 通信会影响耗时。

| 每行候选块 | Triton 打分与 CANN TopK |
| --- | --- |
| 8192 | 70.93 μs |
| 62500 | 436.54 μs |
| 65537 | 480.88 μs |

64 头、9 token、K=64、V=128 的 AscendC 实测中，省略初始状态时曾出现最终状态缺失。Python 入口为非对称分支显式构造 FP32 零状态。此修复不覆盖直接调用 `torch.ops.npu.chunk_kda_fwd` 的场景，接入应使用上文的公共入口。
