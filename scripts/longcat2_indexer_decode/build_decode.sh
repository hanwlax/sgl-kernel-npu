#!/usr/bin/env bash
# Build only sgl_kernel_npu; do not rebuild or install DeepEP.
set -eo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(git -C "$script_dir" rev-parse --show-toplevel)
cd "$repo_root"
variant=${1:-decode}
[[ "$variant" == base || "$variant" == decode ]] || { echo 'Usage: build_decode.sh base|decode' >&2; exit 1; }

if [[ $(uname -m) != aarch64 ]]; then
    echo 'Build on the green-zone aarch64 CANN host.' >&2
    exit 1
fi
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    echo 'Tracked source changes found; commit or inspect before building.' >&2
    exit 1
fi
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
fi
marker=python/sgl_kernel_npu/sgl_kernel_npu/_indexer_decode_build.json
[[ ! -e "$marker" ]] || { echo "Refusing to overwrite $marker" >&2; exit 1; }
kernel_header=csrc/indexer/mlp_lightning_indexer/op_kernel/lightning_indexer_service_vector.h
backup_dir=$(mktemp -d)
cp -- "$kernel_header" "$backup_dir/header"
cp -- config.ini "$backup_dir/config.ini"
cleanup() {
    cp -- "$backup_dir/header" "$kernel_header"
    cp -- "$backup_dir/config.ini" config.ini
    rm -f -- "$marker" "$backup_dir/header" "$backup_dir/config.ini"
    rmdir -- "$backup_dir"
}
trap cleanup EXIT
python3 - "$marker" "$variant" "$kernel_header" <<'PY'
import configparser
import hashlib
import json
import subprocess
import sys
from pathlib import Path

variant = sys.argv[2]
header = Path(sys.argv[3])
text = header.read_text()
assert text.count("#define LONGCAT2_INDEXER_DECODE_WARMUP 1") == 1
if variant == "base":
    header.write_text(text.replace("#define LONGCAT2_INDEXER_DECODE_WARMUP 1",
                                   "#define LONGCAT2_INDEXER_DECODE_WARMUP 0"))
config = configparser.ConfigParser()
config.read("config.ini")
version = config["global"]["version"].split("+", 1)[0] + "+lcidx" + variant + "1"
config["global"]["version"] = version
with open("config.ini", "w") as f:
    config.write(f)
paths = ["csrc/indexer/mlp_lightning_indexer/op_kernel/" + name for name in
         ("lightning_indexer_vector.h", "lightning_indexer_service_vector.h")]
record = dict(optimization="single-query-decode-growing-topk-v1", variant=variant, version=version,
              baseline="dd4fecb73912bd5143e20ae61c7b913793eb76cb",
              git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths})
Path(sys.argv[1]).write_text(json.dumps(record, indent=2))
print("INDEXER_BUILD", json.dumps(record), flush=True)
PY
export SGL_KERNEL_NPU_ENABLE_LONGCAT2=1
bash build.sh -a kernels "${SOC_VERSION:-Ascend950PR_9599}"
python3 - "$marker" <<'PY'
import hashlib
import json
import sys
import zipfile
from pathlib import Path

marker = Path(sys.argv[1])
version = json.loads(marker.read_text())["version"]
wheels = list(Path("output").glob(f"sgl_kernel_npu-{version}-*.whl"))
if len(wheels) != 1:
    raise RuntimeError(f"Expected one wheel for {version}: {wheels}")
wheel = wheels[0]
with zipfile.ZipFile(wheel) as archive:
    name = "sgl_kernel_npu/_indexer_decode_build.json"
    assert json.loads(archive.read(name)) == json.loads(marker.read_text())
    names = archive.namelist()
    assert any("_cann/" in n and n.endswith("libcust_opapi.so") for n in names), "No bundled CANN vendor"
record = dict(wheel=str(wheel.resolve()), sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
              build=json.loads(marker.read_text()))
(wheel.parent / ("indexer_" + record["build"]["variant"] + "_build.json")).write_text(json.dumps(record, indent=2))
print("INDEXER_WHEEL", json.dumps(record), flush=True)
PY
