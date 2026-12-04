"""Exercise the release workflow's dispatch matrix without a self-hosted runner."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/pypi.yml"


def select(soc="all", arch="all"):
    step = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["select"]["steps"][0]
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "output"
        env = dict(os.environ, ROWS=step["env"]["ROWS"], REQUESTED_SOC=soc,
                   REQUESTED_ARCH=arch, GITHUB_OUTPUT=str(output))
        subprocess.run([sys.executable, "-c", step["run"]], env=env, check=True)
        return {name: json.loads(value)["include"]
                for name, value in (line.split("=", 1) for line in output.read_text().splitlines())}


class TlaReleaseMatrixTests(unittest.TestCase):
    def test_full_matrix_builds_eight_a5_wheels_and_publishes_each_tier_once(self):
        rows = select()
        a5 = [row for row in rows["build_matrix"] if row["tier"] == "a5"]
        versions = {"3.10", "3.11", "3.12", "3.13"}
        self.assertEqual(len(a5), 8)
        self.assertEqual({(row["arch"], row["python"]) for row in a5},
                         {(arch, version) for arch in ("x86_64", "aarch64") for version in versions})
        self.assertEqual([row["tier"] for row in rows["publish_matrix"]], ["a2", "a3", "a5"])

    def test_single_arch_dispatch_and_non_dsl_tier(self):
        a5 = select("ascend950", "aarch64")["build_matrix"]
        self.assertEqual(len(a5), 4)
        for row in a5:
            self.assertIn("arm64", json.loads(row["runner_labels"]))
            self.assertEqual(row["image"], "fla-npu-ci:tla-py" + row["python"])
        a2 = select("ascend910b", "aarch64")["build_matrix"]
        self.assertEqual(len(a2), 1)
        self.assertNotIn("python", a2[0])
