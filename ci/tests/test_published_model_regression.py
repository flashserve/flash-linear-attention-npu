"""Published-version identity, selection and complete model-report contracts."""
from datetime import date
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from urllib.error import HTTPError, URLError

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
        config = self.servers()
        self.assertEqual(len(workflow.matrix("both", defaults=json.dumps(config))["include"]), 2)
        with self.assertRaises(ValueError):
            workflow.matrix("both")
        with self.assertRaises(ValueError):
            workflow.matrix("a2", json.dumps({"a2": dict(config["a2"], labels=[])}))
        custom = {"a2": dict(config["a2"], host="192.0.2.30")}
        self.assertEqual(workflow.matrix("a2", json.dumps(custom), json.dumps(config))["include"][0]["host"], "192.0.2.30")
        for changes in ({"ci_root": "/"}, {"ci_root": "/srv/../tmp"}, {"host": "not-an-ip"},
                        {"arch": "unknown"}, {"labels": ["self-hosted", "linux", "X64"]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                workflow.matrix("a2", json.dumps({"a2": dict(config["a2"], **changes)}))

    def servers(self):
        return {tier: dict(host=f"192.0.2.{number}", arch=arch, ci_root="/srv/fla-ci",
                           labels=["self-hosted", "linux", cpu, "model-" + tier])
                for tier, number, arch, cpu in (("a2", 10, "aarch64", "ARM64"), ("a5", 20, "x86_64", "X64"))}

    def runners(self):
        return [dict(id=i, status="online", busy=True, labels=[{"name": label.upper()} for label in server["labels"]])
                for i, server in enumerate(self.servers().values(), 1)]

    def test_runner_labels_must_match_exactly_one_online_registered_node(self):
        def result():
            return workflow.matrix("both", defaults=json.dumps(self.servers()))
        runners = self.runners()
        self.assertEqual([r["runner_id"] for r in workflow.bind_runners(result(), runners)["include"]], [1, 2])
        # Offline duplicates count too; otherwise routing changes when they reconnect.
        for inventory in ([], runners[1:], [dict(runners[0], status="offline"), runners[1]],
                          runners + [dict(runners[0], id=3, status="offline")]):
            with self.subTest(inventory=inventory), self.assertRaises(ValueError):
                workflow.bind_runners(result(), inventory)

    def test_runner_inventory_reads_every_page_and_fails_closed(self):
        runners = self.runners()
        pages = [io.BytesIO(json.dumps(dict(total_count=2, runners=[r])).encode()) for r in runners]
        with patch.object(workflow, "urlopen", side_effect=pages) as request:
            self.assertEqual(workflow.registered_runners("owner/repo", "test-credential"), runners)
            self.assertIn("page=2", request.call_args_list[1].args[0].full_url)
        with self.assertRaises(ValueError):
            workflow.registered_runners("owner/repo", "")
        for error in (HTTPError("https://api.github.com", 403, "denied", {}, None), URLError("unreachable")):
            with patch.object(workflow, "urlopen", side_effect=error), self.assertRaises(ValueError) as caught:
                workflow.registered_runners("owner/repo", "test-credential")
            self.assertNotIn("test-credential", str(caught.exception))
        for inventory in ([], [runners[0], runners[0]]):
            with patch.object(workflow, "urlopen", return_value=io.BytesIO(json.dumps(dict(total_count=2, runners=inventory)).encode())), \
                    self.assertRaises(ValueError):
                workflow.registered_runners("owner/repo", "test-credential")

    def test_prepare_rejects_ambiguous_routing_before_resolving_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            env = dict(MODEL_PLATFORMS="both", MODEL_SOURCE="package", MODEL_DEFAULT_SERVERS=json.dumps(self.servers()),
                       MODEL_SERVERS="", MODEL_RUNNER_READ_TOKEN="test-credential", GITHUB_REPOSITORY="owner/repo",
                       GITHUB_OUTPUT=str(output), CI_MODEL_PACKAGE_VERSION="26.11.0", CI_MODEL_CHANNEL="release")
            runners = self.runners()
            with patch.dict(workflow.os.environ, env), patch.object(sys, "argv", ["workflow.py", "prepare"]), \
                    patch.object(workflow, "registered_runners", return_value=runners + [dict(runners[0], id=3)]), \
                    patch.object(workflow, "resolve") as resolve, self.assertRaises(ValueError):
                workflow.main()
            self.assertFalse(output.exists())
            resolve.assert_not_called()
            with patch.dict(workflow.os.environ, env), patch.object(sys, "argv", ["workflow.py", "prepare"]), \
                    patch.object(workflow, "registered_runners", return_value=runners), patch.object(workflow, "resolve") as resolve:
                workflow.main()
            rows = json.loads(output.read_text().removeprefix("matrix="))["include"]
            self.assertEqual([r["runner_id"] for r in rows], [1, 2])
            self.assertEqual(resolve.call_count, 2)
            self.assertNotIn("test-credential", output.read_text())

    def test_local_prepare_skips_mirror_only_for_valid_package_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            env = dict(MODEL_PLATFORMS="both", MODEL_SOURCE="package", MODEL_DEFAULT_SERVERS=json.dumps(self.servers()),
                       MODEL_SERVERS="", GITHUB_REPOSITORY="owner/repo", GITHUB_OUTPUT=str(output),
                       CI_MODEL_PACKAGE_VERSION="26.11.0", CI_MODEL_CHANNEL="release", CI_MODEL_LOCAL_BUILD="build-1")
            with patch.dict(workflow.os.environ, env), patch.object(sys, "argv", ["workflow.py", "prepare"]), \
                    patch.object(workflow, "registered_runners", return_value=self.runners()), \
                    patch.object(workflow, "resolve") as resolve:
                workflow.main()
                self.assertEqual(len(json.loads(output.read_text().removeprefix("matrix="))["include"]), 2)
                for change in (dict(MODEL_SOURCE="pr"), dict(MODEL_SOURCE="branch"),
                               dict(CI_MODEL_LOCAL_BUILD="../build"), dict(CI_MODEL_PACKAGE_VERSION="latest")):
                    with self.subTest(change=change), patch.dict(workflow.os.environ, change), self.assertRaises(ValueError):
                        workflow.main()
                resolve.assert_not_called()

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
