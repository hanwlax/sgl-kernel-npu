#!/usr/bin/env bash
set -eo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(git -C "$script_dir" rev-parse --show-toplevel)
[[ $# == 1 && "$1" == /* ]] || { echo 'Usage: run_ab.sh /absolute/new/output-directory' >&2; exit 1; }
ab_dir=$1
[[ ! -e "$ab_dir" ]] || { echo 'Output directory must be new.' >&2; exit 1; }
mkdir -p "$ab_dir"
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
fi
export ASCEND_RT_VISIBLE_DEVICES=${PHYSICAL_DEVICE:-0}
for variant in base decode; do
    wheel=$(python3 - "$repo_root/output/indexer_${variant}_build.json" "$repo_root" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

record = json.loads(Path(sys.argv[1]).read_text())
head = subprocess.check_output(["git", "-C", sys.argv[2], "rev-parse", "HEAD"], text=True).strip()
assert record["build"]["git_head"] == head, "Stale wheel; rebuild at current HEAD"
wheel = Path(record["wheel"])
assert hashlib.sha256(wheel.read_bytes()).hexdigest() == record["sha256"], "Wheel hash changed"
print(wheel)
PY
)
    python3 -m pip install --no-index --no-deps --target "$ab_dir/${variant}_env" "$wheel"
    PYTHONPATH="$ab_dir/${variant}_env${PYTHONPATH:+:$PYTHONPATH}" \
        python3 "$script_dir/probe.py" run \
        --variant "$variant" --require-root "$ab_dir/${variant}_env" \
        --device 0 --suite all --graph-check --banks 4 --checks 64 --repeats 64 \
        --out "$ab_dir/$variant" 2>&1 | tee "$ab_dir/${variant}.log"
done
python3 "$script_dir/probe.py" compare --base "$ab_dir/base" --decode "$ab_dir/decode" \
    2>&1 | tee "$ab_dir/compare.log"
echo "Results: $ab_dir/compare.log (kernel microseconds; not service TPOT)"
