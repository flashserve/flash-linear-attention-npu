"""Exercise the model host entry without Docker, NPU access or network requests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.name == "posix", "Linux host entry")
class ModelHostTest(unittest.TestCase):
    def test_shared_cache_modes_and_isolated_reports(self):
        for mode in ("auto", "require"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(prefix="model host ") as tmp:
                root = Path(tmp)
                scripts = root / "repo/ci/model_cases"
                scripts.mkdir(parents=True)
                shutil.copy(ROOT / "ci/model_cases/run_host.sh", scripts / "run_host.sh")
                (scripts / "package.py").write_text("# Resolver is tested separately; no network in the host test.\n")
                (scripts.parent / "run_ci_container.sh").write_text("#!/bin/bash\npython3 - <<'PY'\n"
                    "import json,os\nfrom pathlib import Path\n"
                    "Path(os.environ['RECORD']).write_text(json.dumps(dict(os.environ)))\nPY\n")
                record = root / "environment.json"
                env = dict(os.environ, CI_ROOT=str(root / "ci root"), CI_ACCURACY_PLATFORM="a2",
                    CI_MODEL_PACKAGE_VERSION="0.dev20261208+main.da487f9", CI_MODEL_HARNESS_SHA="a" * 40,
                    CI_MODEL_CACHE_MODE=mode, CI_ACCURACY_RUN_ID="test", CI_ACCURACY_RUN_ATTEMPT="1",
                    NPU_CI_PR_NUMBER="1532", CI_FULL_RESOURCE_RUNNER_IPS="192.0.2.10", RECORD=str(record))
                for name in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_ENV"):
                    env.pop(name, None)
                result = subprocess.run(["bash", str(scripts / "run_host.sh")], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = json.loads(record.read_bytes())
                cache = str(root / "ci root/cache_root/atk-reference/main")
                self.assertEqual(actual["CI_CPU_REFERENCE_HOST_BASE"], cache)
                if mode == "auto":
                    self.assertEqual(actual["CI_CPU_REFERENCE_HOST_DIR"], cache)
                else:
                    self.assertNotIn("CI_CPU_REFERENCE_HOST_DIR", actual)
                self.assertEqual(actual["CI_CONTAINER_COMMAND"], "bash ci/model_cases/run_package.sh")
                self.assertNotIn("NPU_CI_PR_NUMBER", actual)
                self.assertNotIn("CI_FULL_RESOURCE_RUNNER_IPS", actual)
                self.assertTrue(Path(actual["CI_HOST_TMPDIR"]).is_relative_to(root / "ci root/results/model-regression"))
                record.unlink()
                env.pop("CI_ROOT")
                missing_root = subprocess.run(["bash", str(scripts / "run_host.sh")], env=env, capture_output=True, text=True)
                self.assertNotEqual(missing_root.returncode, 0)
                self.assertIn("CI_ROOT", missing_root.stderr)
                self.assertFalse(record.exists())


if __name__ == "__main__":
    unittest.main()
