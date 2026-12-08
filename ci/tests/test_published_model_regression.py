"""Published-version identity, selection and complete model-report contracts."""
from datetime import date
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parents[1] / "model_cases"
sys.path.insert(0, str(HERE))
import package
import workflow
import run as models


class PublishedModelsTest(unittest.TestCase):
    def test_only_complete_versions_are_accepted(self):
        for version, channel in (("26.11.0", "release"), ("0.dev20261208+main.da487f9", "nightly"),
                                 ("26.11.0.dev20261208+db3d36b", "nightly")):
            self.assertEqual(package.validate_version(version, channel), version)
        for version in ("latest", "0.*", "0.dev20261208", "==26.11.0", "26.11.0; echo bad", ""):
            with self.subTest(version=version), self.assertRaises(ValueError):
                package.validate_version(version, "nightly")

    def test_exact_local_version_and_architecture_not_latest(self):
        index = package.MIRROR + "nightly/flash-linear-attention-npu-a2/"
        requested = "0.dev20261208+main.da487f9"
        filenames = [f"flash_linear_attention_npu_a2-{v}-py3-none-manylinux_2_34_{arch}.whl"
                     for v in (requested, "0.dev20261208+main.fffffff") for arch in ("aarch64", "x86_64")]
        html = "".join(f'<a href="{name}">{name}</a>' for name in filenames)
        row = package.select_wheel(html, index, "a2", requested, "aarch64")
        self.assertEqual(row["filename"], filenames[0])
        self.assertTrue(row["url"].startswith(index))
        with self.assertRaises(ValueError):
            package.select_wheel(html, index, "a2", "0.dev20261208+main.aaaaaaa", "aarch64")
        with self.assertRaises(ValueError):
            package.select_wheel('<a href="https://example.com/' + filenames[0] + '">x</a>', index, "a2", requested, "aarch64")

    def test_wheel_internal_metadata_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.whl"
            with zipfile.ZipFile(path, "w") as out:
                out.writestr("test.dist-info/METADATA", "Name: flash-linear-attention-npu-a5\nVersion: 26.11.0\n")
            package.check_wheel(path, dict(package="flash-linear-attention-npu-a5", version="26.11.0"))
            with self.assertRaises(ValueError):
                package.check_wheel(path, dict(package="flash-linear-attention-npu-a2", version="26.11.0"))

    def test_report_missing_failed_or_wrong_identity_cannot_pass(self):
        version = "0.dev20261208+main.da487f9"
        with tempfile.TemporaryDirectory() as tmp, patch.object(workflow, "plan", return_value=[{"id": "one"}]):
            root = Path(tmp)
            def aggregate():
                return workflow.aggregate(root, ("a2", "a5"), version, "harness", "123", "1")[0]
            for tier in ("a2", "a5"):
                folder = root / f"model-cases-{tier}-123-1/model-cases"
                folder.mkdir(parents=True)
                row = dict(platform=tier, head_sha="harness", run_id="123", attempt="1", package_version=version,
                           executed=1, cases={"one": True})
                (folder / "summary.json").write_text(json.dumps(row))
                (folder / "package.json").write_text(json.dumps(dict(version=version, platform=tier,
                                                                     sha256="a" * 64, imported_path="/env/fla_npu/__init__.py")))
                self.assertEqual(aggregate(), tier == "a5")
            for change in ({"run_id": "old"}, {"cases": {"one": False}}, {"cases": {}}, {"package_version": "wrong"}):
                (folder / "summary.json").write_text(json.dumps(dict(row, **change)))
                self.assertFalse(aggregate())

    def test_invalid_custom_server_selection_fails_before_dispatch(self):
        self.assertEqual(len(workflow.matrix("both")["include"]), 2)
        with self.assertRaises(ValueError):
            workflow.matrix("a2", json.dumps({"a2": dict(host="179.184.3.3", arch="aarch64", labels=[])}))

    def test_case_timeout_is_recorded_and_later_case_runs(self):
        from types import SimpleNamespace
        from subprocess import TimeoutExpired
        cases = [dict(id=x, suite="gdn", entry="decode", tensor_seed=1) for x in ("first", "second")]
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            def launch(command, **kwargs):
                ident = command[-1]
                calls.append(ident)
                if ident == "first":
                    raise TimeoutExpired(command, kwargs["timeout"])
                models.save(Path(tmp) / "second.json", dict(cases[1], passed=True, output={"passed": True}, state={"passed": True}))
                return SimpleNamespace(returncode=0)
            argv = ["run.py", "--platform", "a2", "--date", "2026-12-08", "--report-dir", tmp, "--case-timeout", "1"]
            with patch.object(models, "plan", return_value=cases), patch.object(sys, "argv", argv), \
                    patch.object(models.subprocess, "run", side_effect=launch):
                self.assertEqual(models.main(), 1)
            self.assertEqual(calls, ["first", "second"])
            self.assertEqual(json.loads((Path(tmp) / "first.json").read_bytes())["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
