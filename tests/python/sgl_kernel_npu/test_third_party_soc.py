"""Offline coverage of the public wheel planner. No CANN installation needed."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class TestThirdPartySoc(unittest.TestCase):
    def plan(self, arch, *options, version="9.2.0", error=None):
        result = subprocess.run(
            [
                sys.executable,
                "setup.py",
                "--arch-version",
                arch,
                "--plan",
                "--cann-version",
                version,
                *options,
            ],
            cwd=ROOT,
            capture_output=True,
            check=False,
            text=True,
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_dsv41_a2_vendors(self):
        for version in ("9.2.0", "9.3.0"):
            with self.subTest(version=version):
                plan = self.plan(
                    "2201", "--third-party-soc", "ascend910b", version=version
                )
                vendors = {item["name"]: item["ops"] for item in plan}
                self.assertTrue(
                    {
                        "lightning_indexer_v2",
                        "sparse_lightning_indexer",
                        "sparse_flash_mla",
                        "sparse_flash_mla_metadata",
                    }.issubset(vendors["sgl_ops_transformer"])
                )
                self.assertIn(
                    "compressor_v2", vendors["sgl_ops_transformer_experimental"]
                )
                self.assertIn("sgl_ops_transformer_dsv4", vendors)
                for item in plan:
                    self.assertEqual(item["soc"], "ascend910b")
                    self.assertIn("--soc=ascend910b", item["commands"][0])
                    self.assertNotIn("ascend910_93", str(item["commands"]))

    def test_defaults_and_explicit_targets(self):
        for arch, soc in (("2201", "ascend910_93"), ("3510", "ascend950")):
            with self.subTest(arch=arch):
                plan = self.plan(arch)
                self.assertEqual({item["soc"] for item in plan}, {soc})
                self.assertEqual(plan, self.plan(arch, "--third-party-soc", soc))

    def test_recipes_profile(self):
        plan = self.plan(
            "2201",
            "--third-party",
            "cann_recipes_infer",
            "--third-party-soc",
            "ascend910b",
            version="9.1.0",
        )
        self.assertIn("-DASCEND_COMPUTE_UNIT=ascend910b", plan[0]["commands"][0])

    def test_incompatible_options(self):
        for arch, soc in (
            ("3510", "ascend910b"),
            ("2201", "ascend950"),
            ("2201", "unknown"),
        ):
            self.plan(arch, "--third-party-soc", soc, error="Invalid third-party SoC")
        for args in (("--artifact", "run"), ("--without-third-party",)):
            self.plan(
                "2201",
                "--third-party-soc",
                "ascend910b",
                *args,
                error="requires a wheel",
            )


if __name__ == "__main__":
    unittest.main()
