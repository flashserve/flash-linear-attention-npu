"""Contract for native build selection and hosted mirror verification."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ci/model_cases"))
import package
import verify_mirror as mirror


class LocalModelsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.build = self.root / "oneoffs/build-1"
        self.build.mkdir(parents=True)
        self.dest = self.root / "model-cases-a2-123-1"
        (self.dest / "model-cases").mkdir(parents=True)
        self.wheel = self.build / "flash_linear_attention_npu_a2-26.11.0-py3-none-manylinux_2_34_aarch64.whl"
        with zipfile.ZipFile(self.wheel, "w") as z:
            z.writestr("pkg.dist-info/METADATA", "Name: flash-linear-attention-npu-a2\nVersion: 26.11.0\n")
        sha = hashlib.sha256(self.wheel.read_bytes()).hexdigest()
        entry = dict(soc="ascend910b", arch="arm", name=self.wheel.name, path=str(self.wheel),
                     sha256=sha, size=self.wheel.stat().st_size,
                     installation=dict(status="success", sha256=sha, wheel=self.wheel.name))
        self.data = dict(arch="arm", status="success", version="26.11.0", head_sha="a" * 40, wheels=[entry])

    def stage(self):
        (self.build / "validated-release.json").write_text(json.dumps(self.data))
        with patch.dict(os.environ, CI_ROOT=str(self.root)), patch.object(package, "urlopen") as fetch:
            spec = package.local_spec("a2", "26.11.0", "release", "aarch64", "build-1", self.dest)
            fetch.assert_not_called()
            return spec

    def test_local_then_exact_mirror(self):
        spec = self.stage()
        self.assertEqual((self.dest / self.wheel.name).read_bytes(), self.wheel.read_bytes())
        (self.dest / "resolved-package.json").write_text(json.dumps(spec))
        installed = dict(spec, imported_path="/tmp/site/fla_npu/__init__.py", opp_path="/tmp/site/fla_npu/opp")
        path = self.dest / "model-cases/package.json"
        path.write_text(json.dumps(installed))
        args = (self.root, [dict(platform="a2", cpu="aarch64")], "build-1", "26.11.0", "release")
        specs = mirror.installed_specs(*args)
        self.assertEqual(specs, [installed])
        page = f'<a href="{self.wheel.name}">wheel</a>'.encode()
        with patch.object(package, "urlopen", side_effect=[io.BytesIO(b""), io.BytesIO(page)]), \
                patch.object(mirror, "urlopen", return_value=io.BytesIO(self.wheel.read_bytes())) as download, \
                patch.object(mirror.time, "sleep") as sleep:
            verified = list(mirror.compare(specs))
        sleep.assert_called_once()
        download.assert_called_once()
        self.assertEqual(verified[0][1], package.MIRROR + "flash-linear-attention-npu-a2/" + self.wheel.name)
        path.write_text(json.dumps(dict(installed, sha256="0" * 64)))
        with self.assertRaises(ValueError):
            mirror.installed_specs(*args)

    def test_cross_platform_commits_must_match(self):
        a2 = self.stage()
        a5 = dict(a2, platform="a5", architecture="x86_64", package="flash-linear-attention-npu-a5",
                  build_sha="b" * 40, filename=a2["filename"].replace("a2", "a5").replace("aarch64", "x86_64"))
        rows = []
        for spec in (a2, a5):
            dest = self.root / f"model-cases-{spec['platform']}-123-1"
            (dest / "model-cases").mkdir(parents=True, exist_ok=True)
            (dest / "resolved-package.json").write_text(json.dumps(spec))
            installed = dict(spec, imported_path="/tmp/site/fla_npu/__init__.py", opp_path="/tmp/site/fla_npu/opp")
            (dest / "model-cases/package.json").write_text(json.dumps(installed))
            rows.append(dict(platform=spec["platform"], cpu=spec["architecture"]))
        with self.assertRaisesRegex(ValueError, "one build commit"):
            mirror.installed_specs(self.root, rows, "build-1", "26.11.0", "release")

    def test_staged_wheel_is_checked_again_before_pip(self):
        spec = self.stage()
        (self.dest / self.wheel.name).write_bytes(b"changed after staging")
        with patch.object(package.subprocess, "run") as pip, self.assertRaisesRegex(ValueError, "SHA256"):
            package.install(spec, {}, self.root / "site", self.dest / "resolved-package.json")
        pip.assert_not_called()

    def test_invalid_receipt_or_path(self):
        entry = self.data["wheels"][0]
        outside = self.root / self.wheel.name
        outside.write_bytes(self.wheel.read_bytes())
        for change in (dict(version="26.12.0"), dict(status="failure"), dict(arch="x86"), dict(head_sha="bad"),
                       dict(wheels=[]), dict(wheels=[entry, entry]), dict(wheels=[dict(entry, path=str(outside))]),
                       dict(wheels=[dict(entry, installation=dict(status="failed"))])):
            with self.subTest(change=change), patch.dict(self.data, change), self.assertRaises(ValueError):
                self.stage()
        self.wheel.write_bytes(b"modified after validation")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.stage()

    def test_missing_or_different_mirror_cannot_pass(self):
        spec = self.stage()
        with patch.object(mirror, "resolve", side_effect=package.WheelPending()), self.assertRaises(TimeoutError):
            list(mirror.compare([spec], timeout=0))
        for filename in (self.wheel.name, "other.whl"):
            remote = dict(filename=filename, url=package.MIRROR + filename)
            with patch.object(mirror, "resolve", return_value=remote), \
                    patch.object(mirror, "urlopen", return_value=io.BytesIO(b"x" * spec["bytes"])), \
                    patch.object(mirror.time, "sleep") as sleep, self.assertRaisesRegex(ValueError, "mismatch"):
                list(mirror.compare([spec]))
            sleep.assert_not_called()

    def test_local_workflow_verifies_off_the_npu(self):
        doc = yaml.load((ROOT / ".github/workflows/model-regression.yml").read_text(encoding="utf8"),
                        Loader=yaml.BaseLoader)
        self.assertEqual(doc["on"]["workflow_dispatch"]["inputs"]["local_build"]["default"], "")
        jobs = doc["jobs"]
        self.assertIn("CI_MODEL_LOCAL_BUILD", str(jobs["resolve"]["steps"]))
        self.assertIn("CI_MODEL_LOCAL_BUILD", str(jobs["models"]["steps"]))
        job = jobs["verify-mirror"]
        self.assertEqual(job["needs"], ["resolve", "models"])
        self.assertIn("inputs.local_build != ''", job["if"])
        self.assertEqual(job["runs-on"], "ubuntu-latest")
        self.assertIn("verify_mirror.py", job["steps"][-1]["run"])


if __name__ == "__main__":
    unittest.main()
