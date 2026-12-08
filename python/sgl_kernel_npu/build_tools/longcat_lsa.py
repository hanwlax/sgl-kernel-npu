"""Build the selected CANN 950 LongCat adapters into a staged Python package."""

import subprocess
import sys


def build_longcat_lsa(source_root, build_dir, package, *, soc="Ascend950DT_9582", jobs=2):
    subprocess.run(
        [
            "cmake", "-S", str(source_root / "csrc/indexer/longcat_lsa_v2"),
            "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release",
            f"-DSOC_VERSION={soc}", f"-DPython3_EXECUTABLE={sys.executable}",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "--parallel", str(jobs)], check=True)
    subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(package.resolve())], check=True)
