# LongCat 2.0 LSA V2 on Ascend 950DT

These optional adapters back the LongCat LSA V2 decode and target-verify paths
in SGLang. Build with CANN 9.2.0 and a Python environment with PyTorch and
torch_npu. The exact adapter builds against the LightningIndexerV2 headers
provided by CANN.

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S csrc/indexer/longcat_lsa_v2 -B build/longcat-lsa-v2 -DCMAKE_BUILD_TYPE=Release
cmake --build build/longcat-lsa-v2 -j 2
```

The default target is Ascend950DT_9582 (32 Cube cores). On Ascend950DT_9572,
pass `-DSOC_VERSION=Ascend950DT_9572` when configuring CMake so the exact
kernel and its metadata use 28 Cube cores. Rebuild the adapter when switching
between these targets.

For a wheel, select the command matching the target from the repository root.

```sh
SGL_KERNEL_NPU_ENABLE_LONGCAT2=1 bash build.sh -a kernels Ascend950DT_9572
# Or for the 32-core target
SGL_KERNEL_NPU_ENABLE_LONGCAT2=1 bash build.sh -a kernels Ascend950DT_9582
```

Install the resulting wheel from `output/`. Set both SGLang model overrides
`longcat_npu_lsa_v2_library` and `longcat_npu_lsa_v2_exact_library` to JSON
`true` to load the adapters from the package. Explicit paths are also supported
for standalone builds. The measured setup used `longcat_npu_lsa_v2_exact_topk=1024` and enabled
`longcat_npu_lsa_v2_exact_restore`, `longcat_npu_lsa_v2_device_metadata`,
and `longcat_npu_lsa_v2_sort_scores`.

The exact path supports BF16 queries with 32 heads of dimension 128 and
single-head BF16 keys in 128-token pages. It supports up to 32 query tokens
per request. Device-side metadata supports up to four requests. The window
restoration kernel uses the LongCat 2.0 sink length of 16, local window length
of 1,024, and a 2,048-index output.
