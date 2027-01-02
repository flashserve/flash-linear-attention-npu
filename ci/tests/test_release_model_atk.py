"""Release-only ATK contracts. All execution is simulated, with no NPU or network."""

from contextlib import redirect_stderr
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ci/model_cases"))
import package
import release_atk


class ReleaseAtkTest(unittest.TestCase):
    def test_job_only_after_release_models_and_summary(self):
        doc = yaml.load((ROOT / ".github/workflows/model-regression.yml").read_text(encoding="utf8"),
                        Loader=yaml.BaseLoader)
        jobs = doc["jobs"]
        job = jobs["release-atk"]
        self.assertEqual(job["needs"], ["resolve", "models", "summarize"])
        self.assertEqual(job["if"], "success() && inputs.source == 'package' && inputs.channel == 'release'")
        self.assertEqual(job["strategy"], jobs["models"]["strategy"])
        self.assertEqual(job["runs-on"], jobs["models"]["runs-on"])
        self.assertIn("needs.models.outputs.report_attempt", job["env"]["CI_MODEL_ATTEMPT"])
        self.assertEqual(jobs["verify-mirror"]["needs"], ["resolve", "models"])
        upload = job["steps"][-1]
        self.assertEqual(upload["if"], "always()")
        self.assertNotIn(".whl", upload["with"]["path"])
        self.assertIn("release-atk/summary.md", upload["with"]["path"])

    def test_enabled_groups_match_non_incremental_matrix(self):
        path = ROOT / "tests/atk/smoke/run.py"
        spec = importlib.util.spec_from_file_location("release_smoke_catalog", path)
        smoke = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smoke)
        matrix = json.loads(subprocess.check_output([sys.executable, str(path), "matrix"]))["include"]
        for tier, arch in (("a2", "arch22"), ("a5", "arch35")):
            groups = release_atk.full_plan(smoke, tier)
            self.assertEqual({s["op"] for s, _ in groups}, {r["op"] for r in matrix if r["platform"] == arch})
            for suite, cases in groups:
                self.assertEqual(suite["platform"], tier.upper())
                self.assertEqual(len(cases), suite["count"])

    def test_empty_selection_fails(self):
        smoke = SimpleNamespace(load_catalog=lambda: ({}, [{"platform": "A2", "ci_enabled": False}]))
        with self.assertRaisesRegex(ValueError, "Empty"):
            release_atk.full_plan(smoke, "a2")

    def test_all_groups_run_even_after_failure_or_incomplete_evidence(self):
        entries = [dict(platform="A2", op=op) for op in ("one", "two", "three")]
        groups = lambda e: [(dict(e, group="group"), [{"id": 1}, {"id": 2}])]
        good = [{"ok": True}] * 2
        for results, passed in (([RuntimeError("failed"), [], good], False), ([good] * 3, True)):
            smoke = SimpleNamespace(load_catalog=lambda: ({}, entries), groups_for=groups,
                                    seeded_case=lambda op, c: c, run_suite=Mock(side_effect=results))
            with tempfile.TemporaryDirectory() as tmp, patch.dict(
                    os.environ, CI_ACCURACY_RUN_ID="1", CI_ACCURACY_RUN_ATTEMPT="2",
                    CI_ACCURACY_HEAD_SHA="a" * 40, CI_ATK_BASE_SHA="ignored"), redirect_stderr(io.StringIO()):
                folder = Path(tmp)
                (folder / "package.json").write_text(json.dumps(dict(channel="release", platform="a2",
                    imported_path="site/fla_npu", opp_path="opp", version="26.11.0", sha256="b" * 64)))
                self.assertEqual(release_atk.execute(smoke, "a2", 0, folder), passed)
                report = json.loads((folder / "summary.json").read_bytes())
                self.assertEqual(smoke.run_suite.call_count, 3)
                self.assertEqual(report["passed_cases"], 6 if passed else 2)
                self.assertEqual(report["expected_cases"], 6)
                self.assertEqual(report["passed"], passed)
                self.assertIn("three", (folder / "summary.md").read_text(encoding="utf8"))

    def test_mirror_and_local_reuse_pinned_wheel_before_pip(self):
        name = "flash_linear_attention_npu_a2-26.11.0-py3-none-manylinux_2_34_aarch64.whl"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            receipt = folder / "model-package.json"
            wheel = folder / name
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("test.dist-info/METADATA", "Name: flash-linear-attention-npu-a2\nVersion: 26.11.0\n")
            raw = buf.getvalue()
            mirror = dict(filename=name, channel="release", platform="a2", architecture="aarch64",
                          version="26.11.0", package="flash-linear-attention-npu-a2", url=package.MIRROR + name)
            with patch.object(package, "urlopen", return_value=io.BytesIO(raw)), \
                    patch.object(package.subprocess, "run", side_effect=RuntimeError("mock pip")), \
                    self.assertRaisesRegex(RuntimeError, "mock pip"):
                package.install(mirror, {}, folder / "site", retain_dir=folder)
            self.assertEqual(wheel.read_bytes(), raw)
            installed = dict(mirror, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                             imported_path="/site/fla_npu", opp_path="/site/fla_npu/opp")
            for extra in ({}, dict(source="local", build="one", build_sha="a" * 40)):
                receipt.write_text(json.dumps(dict(installed, **extra)))
                spec = package.tested_release(receipt, "a2", "26.11.0", "aarch64")
                self.assertNotIn("imported_path", spec)
                wheel.write_bytes(b"changed")
                with patch.object(package, "urlopen") as fetch, patch.object(package.subprocess, "run") as pip:
                    with self.assertRaisesRegex(ValueError, "SHA256"):
                        package.install(spec, {}, folder / "site", receipt)
                    fetch.assert_not_called()
                    pip.assert_not_called()
            for change in (dict(version="26.11.1"), dict(channel="nightly"), dict(platform="a5"),
                           dict(architecture="x86_64"), dict(filename="../" + name), dict(opp_path="")):
                receipt.write_text(json.dumps(dict(installed, **change)))
                with self.assertRaises(ValueError):
                    package.tested_release(receipt, "a2", "26.11.0", "aarch64")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux runner")
    def test_host_uses_previous_model_attempt_but_isolates_atk_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "repo/ci/model_cases"
            scripts.mkdir(parents=True)
            shutil.copy(ROOT / "ci/model_cases/run_host.sh", scripts)
            (scripts.parent / "run_ci_container.sh").write_text(
                "set -eu\ncd \"$CI_HOST_TMPDIR\"\n"
                "test \"$CI_CONTAINER_COMMAND\" = 'bash ci/model_cases/run_package.sh --release-atk'\n"
                "test -z \"${CI_ATK_BASE_SHA:-}\"\ntest -f release.whl\ntest -f model-package.json\n"
                "mkdir release-atk\necho success >release-atk/summary.md\n")
            receipt = root / "receipt.json"
            receipt.write_text("{}")
            env = dict(os.environ, CI_ROOT=tmp, CI_ACCURACY_PLATFORM="a5", CI_MODEL_CHANNEL="release",
                       GITHUB_RUN_ID="321", GITHUB_RUN_ATTEMPT="2", CI_MODEL_ATTEMPT="1",
                       CI_MODEL_PACKAGE_VERSION="26.11.0", CI_MODEL_HARNESS_SHA="b" * 40, CI_ATK_BASE_SHA="old",
                       CI_MODEL_RECEIPT=str(receipt), GITHUB_STEP_SUMMARY=str(root / "step.md"))
            source = root / "results/model-regression/321-1/a5"
            source.mkdir(parents=True)
            command = ["bash", str(scripts / "run_host.sh"), "--release-atk"]
            self.assertNotEqual(subprocess.run(command, env=env, capture_output=True).returncode, 0)
            (source / "release.whl").write_bytes(b"wheel")
            subprocess.run(command, env=env, check=True)
            self.assertEqual((root / "results/release-atk/321-2/a5/release.whl").read_bytes(), b"wheel")
            self.assertEqual((root / "step.md").read_text().strip(), "success")
            self.assertTrue((source / "release.whl").exists())
