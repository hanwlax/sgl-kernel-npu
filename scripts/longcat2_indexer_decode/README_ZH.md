# LongCat2 950DT Indexer decode 第一轮优化

仓库：`hanwlax/sgl-kernel-npu`，分支：`longcat2.0-indexer-decode`。
工具在该仓库的 `scripts/longcat2_indexer_decode/`。基线源码为
`dd4fecb73912bd5143e20ae61c7b913793eb76cb`（`longcat2.0`）。

当前状态：完成源码静态审查与 CPU 自检；尚未在 950DT 编译或运行。
这是需要 A/B 验收的候选，不能据此声称 Indexer 已提速或 TPOT 已达标。

## 现有 profile 人工查看

绿区目录：

```text
/mnt/share/hanwlax/workspace/progress/longcat2_0/d64k_contiguous_profile_20261130_185325/
```

设备 0：

```text
localhost.localdomain_48368_20261130185334685_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json
localhost.localdomain_48368_20261130185334685_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv
```

设备 7 为同目录下 `localhost.localdomain_48375_20261130185334685_ascend_pt/`。
在绿区 PC 用 MindStudio Insight 导入时间线（或 profiler 目录）。无需把 trace 外发。
该采样有 4 个 decode step；汇总 CSV 的整个窗口总量不等于一个 step。
最近无 profile 的平均 TPOT 是 39.0467 ms；带 profile 的 55.7636 ms 不用于验收性能。

## 改了什么

修改 `lightning_indexer_service_vector.h` 和 `lightning_indexer_vector.h`。
只在 Ascend 950、BF16、TND query + PA key、每请求一行 Q、32 heads、
TopK=2048、q/kv block=1、causal 模式、完整 512-token tile 的条件下触发。

每个核段起始的候选尚未攒满 2048 时：

1. 第一块直接保留已排好的 512 对 score/index。
2. 后续按 512+512、1024+512、1536+512 归并，保留全部已积累候选。
3. 满 2048 后恢复原来的 2048+512 归并；部分尾块走原实现。

原 workspace、query/score 数值运算、init/local 强选、分核、跨核 LD 归并不变。
保留初始化的 `(-inf,-1)` 尾部。用 `V_S/S_V` 同步后读取排序队列尾值；
真实 `-inf` 或先前回退留下的哨兵会回退原归并，避免把无效项变成有效索引。
NaN 的排序语义不在本次支持或验证承诺内。

新增尾值检查也有同步成本，所以性能收益必须实测，可能不值得启用。
这轮没有同时重排两个 Vector 子核的任务，未修改 DeepEP、SFA、FP8 格式和 NEXTN。

## 1. 拉取源码

以下在绿区 950DT 的 aarch64 容器里执行。先停止自己的性能测试服务，确认测试卡空闲。
不要清理其他人的进程；出现设备侧崩溃/挂死后停止本轮测试，保留日志。

```bash
set -eo pipefail
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
git clone --branch longcat2.0-indexer-decode --single-branch \
  https://github.com/hanwlax/sgl-kernel-npu.git longcat2-indexer-kernel
cd longcat2-indexer-kernel
git submodule update --init --recursive
export K="$PWD/scripts/longcat2_indexer_decode"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
timeout 60 npu-smi info -i 0 -t health
python3 "$K/probe.py" cpu-self-test
```

已有此专用 checkout 则用 `git pull --ff-only`，不要切换/覆盖当前工作目录中其他开发分支。
健康状态应为 OK。默认用物理卡 0；也可在执行 A/B 时设置 `PHYSICAL_DEVICE=7`，
工具通过可见卡掩码将其映射为逻辑 `--device 0`。

## 2. 编译两个可追溯的 wheel

不能把旧 `2026.9.0` wheel 和分支名相同直接当作源码相同。
当前基线源码版本文件为 `2026.11.0.post4`；这里两版从同一提交编译，只切优化开关。

```bash
set -o pipefail
bash "$K/build_decode.sh" base   2>&1 | tee build_indexer_base.log
bash "$K/build_decode.sh" decode 2>&1 | tee build_indexer_decode.log
git diff --exit-code
cat output/indexer_base_build.json
cat output/indexer_decode_build.json
```

构建入口为现有的 `SGL_KERNEL_NPU_ENABLE_LONGCAT2=1 bash build.sh -a kernels Ascend950PR_9599`。
该目标与本分支已有的 950 编译目标一致；如本机原先使用另一 concrete SOC target，
通过 `SOC_VERSION=实际目标 bash "$K/build_decode.sh" base|decode` 指定，两版必须相同。

脚本只构建 sgl_kernel_npu，不安装，不构建 DeepEP。分别产生带 `+lcidxbase1`、
`+lcidxdecode1` 后缀的 wheel，记录 commit、源文件 SHA256、wheel SHA256。
临时的编译开关和版本文件在退出时恢复。构建前要求 tracked 源码无修改。
wheel 内必须带本次 build 标记和 CANN vendor 库，否则构建脚本失败。

## 3. 隔离运行精度、图重放和单算子性能 A/B

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0/longcat2-indexer-kernel
export K="$PWD/scripts/longcat2_indexer_decode"
export AB="/mnt/share/hanwlax/workspace/progress/longcat2_0/indexer_ab_$(date +%Y%m%d_%H%M%S)"
bash "$K/run_ab.sh" "$AB"
```

`run_ab.sh` 要求输出目录不存在。它验证两份 wheel 的 SHA/commit，然后分别以
`pip --no-index --no-deps --target` 安装到 `$AB/base_env`、`$AB/decode_env`。
不会覆盖系统安装的 sgl_kernel_npu。每一版都是独立 Python 进程，不在一个进程里混载两份 CANN vendor。

测试先小后大：短 KV、512/1024/1536/2048、跨核与非整页尾、同分、signed weights、
idle query、prefill/其他 heads/TopK 回退，最后到目标形状：

```text
query [4,32,128], BF16
key cache [769,128,1,128], BF16
weights [4,32], FP32
block table [4,544], INT32，打乱物理页
真实 KV 65668，前 65536 为共享页，尾部私有
TopK 2048，init 16，local 1024
```

每个 case 4 套确定性输入：使用二进制分数，使 FP32 打分数学可精确表示，
CPU 独立 FP64 参考可严格比较 score-optimal TopK；同分只在分数确实相同时允许不同选择。
原实现与优化实现则要求索引顺序和已定义的返回值逐元素完全一致。
`return_value=False` 也检查索引；不比较此模式未定义的 value 内容。
每版交替输入连续检查 64 次，图捕获后原位切换输入并重放检查 64 次。
性能用预热后的 NPU profiler 采 64 次 `return_value=False` kernel，要求 CSV 中恰有 64 个 Indexer task。
该测试是合成单算子验收，不能证明模型精度或所有实际输入数值都正确。

输出：

```text
$AB/base.log、decode.log             精度/图检查、provenance、逐 case kernel 耗时
$AB/compare.log                     逐元素差异数、A/B 微秒与变化比例
$AB/base/outputs.pt、decode/outputs.pt
$AB/base/summary.json、decode/summary.json
$AB/base/d64k/**/ASCEND_PROFILER_OUTPUT/trace_view.json
$AB/decode/d64k/**/ASCEND_PROFILER_OUTPUT/kernel_details.csv
```

预期所有 `INDEXER_DIFF different_elements=0`，全部检查通过、退出码 0。
`INDEXER_AB` 的 `change_percent < 0` 表示优化版 kernel 耗时降低。
如检查失败或目标 case 更慢，不进入服务；回传 `INDEXER_PROVENANCE / CHECK / DIFF / AB` 与首个异常文本即可。

## 4. 通过后在服务上对照 TPOT

先保存原 wheel：

```bash
export ORIGINAL_WHEEL=/mnt/share/hanwlax/workspace/sgl-kernel-npu/output/sgl_kernel_npu-2026.9.0-cp312-cp312-linux_aarch64.whl
test -r "$ORIGINAL_WHEEL"
sha256sum "$ORIGINAL_WHEEL"
```

原 wheel 已知 SHA 为 `1aa7db7a92133084f22d4712c1dcaa66ab527b6f8dc7b50611c8367ec6cc82a8`。
如果文件已被重建覆盖，不要把它当作原 wheel；先保留当前可回退的安装包。

服务脚本会 `unset PYTHONPATH`，不能靠外层的 `$AB/decode_env` 隐式替换内核。
以下对照需在停服后安装对应 wheel，每一版都重启服务（不重建 DeepEP）：

```bash
# 在 longcat2-indexer-kernel checkout 中选择先 base，后 decode
variant=base
wheel=$(python3 - "$variant" <<'PY'
import json, sys
print(json.load(open("output/indexer_" + sys.argv[1] + "_build.json"))["wheel"])
PY
)
python3 -m pip install --no-index --no-deps --force-reinstall "$wheel"

cd /mnt/share/hanwlax/workspace/progress/longcat2_0
export SGLANG_SOURCE_ROOT="$PWD/longcat2-decode-perf-tools"
export T="$SGLANG_SOURCE_ROOT/test/manual/ascend/longcat2_decode_perf"
MODEL_OVERRIDE_ARGS='{"ngram_embedding_use_global_tp":true,"npu_mla_contiguous_bmm_weights":true}' \
  LOG_FILE="serve_d64k_indexer_${variant}.log" bash "$T/run_perf.sh"
```

保持相同模型、38 层、TP8/attention DP8/EP1、BS4/card、图开启、NEXTN 关闭，
contiguous BMM 保持开启。服务就绪后，另一个终端跑无 profile 的相同请求：

```bash
cd /mnt/share/hanwlax/workspace/progress/longcat2_0
T="$PWD/longcat2-decode-perf-tools/test/manual/ascend/longcat2_decode_perf"
variant=base  # 第二轮改 decode
out="d64k_indexer_${variant}_$(date +%Y%m%d_%H%M%S)"
python3 "$T/run.py" --data d64k_o1k_b32 --out "$out"
cat "$out/summary.json"
```

完成 base 后停止自己的服务，重新到内核 checkout 将 `variant=decode` 安装并起服，再测相同数据。
建议交错重复 base/decode 至少 3 轮；只有逐元素检查通过且稳定更快，才保留优化版。
无 profile TPOT 才是端到端性能验收。当前 39.0467 ms 是历史参考，不替代同机同源码新 base。
需要进一步查看算子时再单独采 profile，不混进 TPOT 对照。

回退时先停自己的服务，再执行：

```bash
python3 -m pip install --no-index --no-deps --force-reinstall "$ORIGINAL_WHEEL"
# 按原服务命令重新启动
```

## 证据与审查记录

目标：验证减少 decode 候选预热阶段归并量是否改善目标形状 kernel 和服务 TPOT。
执行路径：固定源码 → 关闭/开启优化分别构建 → CPU 数学与逐元素 A/B → 图重放 → profiler → 无 profile 服务对照。

2026-12-01 KG 查询：`AscendC MrgSort two sorted lists elementLengths topk reduce vector overhead`。
命中 `ascdevkit_docs_zh_api_simdapi_basicapi_memoryvectorcompute_sortandmergeisasi_mrgsort_elementlengths`，
score `0.8862278461456299`，source_file
`ascend-c-kernel/asc-devkit/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/sort_and_merge_ISASI/MrgSort.md`。
全文核对：950 支持；每队列长度 0–4095（8-byte score/index 对）；目的地址 32B 对齐；
不能源/目的重叠；相同分数优先前项。新归并最大输入 1536+512，复用原 tmpUb，不原地归并。
加载了 `ascendc-tiling-design` 及 `references/sort/patterns.md`。
代码审查技能的 quick-review 配套资源返回 404、资源枚举返回 403；以直接源码审查和独立复审补充，未声称完整执行该缺失工作流。

审查修正：分离输入长度/输出保留长度；真实 -inf 与旧哨兵的同分优先关系需要回退；
核对 V_S/S_V 同步、每请求 reset 和每核非零 S2 起点；探针拒绝非法负索引和输出列表截断。
本地完成 CPU 自检、Python/shell 语法检查、lint 与 diff 检查；另以不调用 SDK 的构建夹具验证 A/B 标记、产物 SHA 和构建成功/失败后源码恢复。NPU 编译、数值、图重放、性能均待绿区执行。
