"""Cross-PR reuse of complete ATK operator results and invalid cache fallbacks."""
from contextlib import redirect_stdout
from io import StringIO
import gzip
import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
from smoke_cache import ResultCache

spec = importlib.util.spec_from_file_location("atk_smoke_run", CI.parent / "tests/atk/smoke/run.py")
atk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(atk)


class SmokeCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, CI_SMOKE_CACHE_DIR=str(self.root / "cache"),
                         CI_SMOKE_RUNTIME="a" * 64, CI_ACCURACY_RUN_ID="123", CI_ACCURACY_HEAD_SHA="old")
        env.start()
        self.addCleanup(env.stop)

    def test_runtime_namespace_corruption_and_origins(self):
        cache = ResultCache()
        key = cache.key("model", {"seed": 15, "lower_bound": -3})
        cache.put(key, {"passed": True})
        with patch.dict(os.environ, CI_ACCURACY_HEAD_SHA="new", CI_ACCURACY_RUN_ID="456"):
            self.assertEqual(ResultCache().get(key)["origin"]["run_id"], "123")
        with patch.dict(os.environ, CI_SMOKE_RUNTIME="b" * 64):
            self.assertIsNone(ResultCache().get(ResultCache().key("model", {"seed": 15, "lower_bound": -3})))
        self.assertIsNone(cache.get(cache.key("model", {"seed": 15, "lower_bound": -2})))
        path = cache.root / (key + ".json.gz")
        entry = json.loads(gzip.decompress(path.read_bytes()))
        entry["value"]["passed"] = False
        path.write_bytes(gzip.compress(json.dumps(entry).encode()))
        self.assertIsNone(cache.get(key))
        path.write_bytes(b"truncated")
        self.assertIsNone(cache.get(key))

    def test_only_complete_operator_is_published_and_reused(self):
        suite = dict(platform="A2", op="probe", group="probe", count=4)
        standard = {"acc": {atk.STANDARD: {}}}
        cases = [dict(id=i, name=f"case-{i}", default_seed=seed, standard=standard)
                 for i, seed in enumerate([0, 2, None])]
        cases.append(dict(id=3, name="case-3", standard=standard))
        runs = []

        def execute(command, **kwargs):
            pending = json.loads(Path(command[command.index("-c") + 1]).read_bytes())
            runs.append({c["id"]: c["default_seed"] for c in pending})
            folder = Path(command[command.index("-o") + 1])
            report = folder / "atk_output/run/report"
            report.mkdir(parents=True)
            for role in ("dut", "low", "high"):
                (folder / ("events." + role)).write_text("\n".join(
                    json.dumps([c["id"], c["name"], [[[1], "bf16"]]]) for c in pending))
            rows = []
            for c in pending:
                passed = not (len(runs) == 2 and c["id"] == 3)
                rows.append({"用例json信息": c, "cpu_cpu_golden_精度通过": passed, "精度详情": {"outputs": [
                    {"filename": "output_0.pt", "result": passed, "new_benchmark_indicate": {"ratio": 1}}]}})
            (report / "native.json").write_text(json.dumps(rows))
            return subprocess.CompletedProcess(command, 0)

        selected = [(dict(suite, group="first", count=2), cases[:2]),
                    (dict(suite, group="second", count=2), cases[2:])]

        def run(name, groups=selected, complete=True):
            output = self.root / name
            output.mkdir()
            atk.run_operator(groups, output, 0, complete=complete)
            return output

        with patch.object(atk, "operator_sources", return_value="probe-sources"), patch.object(atk.subprocess, "run", side_effect=execute):
            with self.assertRaisesRegex(ValueError, "0 missing, 1 failed"):
                run("failed-second-group")
            self.assertFalse(list((self.root / "cache").glob("*.json.gz")))
            run("retry")
            files = list((self.root / "cache").glob("*.json.gz"))
            self.assertEqual(len(files), 1)
            # A fresh runner can restore just the saved operator record.
            restored = self.root / "restored"
            restored.mkdir()
            (restored / files[0].name).write_bytes(files[0].read_bytes())
            with patch.dict(os.environ, CI_SMOKE_CACHE_DIR=str(restored), CI_ACCURACY_RUN_ID="456"):
                hit = run("hit")
            self.assertEqual(len(runs), 4)
            run("one-group", selected[:1], complete=False)
            self.assertEqual(list((self.root / "cache").glob("*.json.gz")), files)
            cases[1]["default_seed"] = 99
            run("changed-seed")
            with patch.dict(os.environ, CI_SMOKE_CACHE_DIR=""):
                run("uncached", [(dict(suite, group="moved", platform="A5"), cases[::-1])])
            baseline = [(dict(s, reference_chain="kernel"), rows) for s, rows in selected]
            run("kernel-chain", baseline)
            switched = [(dict(baseline[0][0], reference_chain="contract"), cases[:2]), baseline[1]]
            with patch.dict(os.environ, PPFM_ATK_CHAIN="kernel"):
                run("contract-chain", switched)
            self.assertEqual(runs[7:], [{0: 0, 1: 99}, runs[1], {0: 0, 1: 99}])

        self.assertEqual(runs[:2], runs[2:4])
        self.assertEqual(runs[0], {0: 0, 1: 2})
        self.assertTrue(all(0 < value < 2**31 for value in runs[1].values()))
        self.assertEqual(runs[4], runs[0])
        self.assertEqual(runs[5], {1: 99})
        self.assertEqual(runs[6], {0: 0, 1: 99, **runs[1]})
        reused = json.loads((hit / "second/cache/report/reused.json").read_bytes())
        self.assertEqual([row["id"] for row in reused], [2, 3])
        self.assertEqual(reused[0]["origin"]["run_id"], "123")
        self.assertTrue(reused[0]["evidence"]["row"]["cpu_cpu_golden_精度通过"])

    def test_extend_restore_and_retry_without_publishing_failures(self):
        cases = [dict(id=i, name=f"conv-{i}", default_seed=10) for i in range(257)]
        suite = dict(op="causal_conv1d", platform="A2", group="accuracy")
        runs = []

        def execute(suite, pending, output, device):
            runs.append([c["id"] for c in pending])
            if output.name == "failure":
                raise ValueError("precision failure on case 256")
            return [dict(shapes=[[1]], row={"用例json信息": case, "cpu_cpu_golden_精度通过": True,
                         "精度详情": {"outputs": [dict(filename="output_0.pt", result=True, new_benchmark_indicate=True)]}})
                    for case in pending]

        def run(name, data):
            output = self.root / name
            output.mkdir()
            log = StringIO()
            with redirect_stdout(log):
                atk.run_operator([(dict(suite, count=len(data)), data)], output, 0, complete=True)
            return log.getvalue()

        with patch.object(atk, "run_suite", side_effect=execute):
            run("baseline", cases[:256])
            cache = ResultCache().root
            first, = cache.glob("*.json.gz")
            original = first.read_bytes()
            with patch.dict(os.environ, CI_ACCURACY_RUN_ID="456"):
                with self.assertRaisesRegex(ValueError, "precision failure"):
                    run("failure", cases)
                self.assertEqual(list(cache.glob("*.json.gz")), [first])
                self.assertEqual(first.read_bytes(), original)
                self.assertIn("256 reused, 1 to run", run("retry", cases))
                self.assertEqual(first.read_bytes(), original)
            snapshots = list(cache.glob("*.json.gz"))
            self.assertEqual(len(snapshots), 2)
            restored = self.root / "new-runner"
            restored.mkdir()
            latest, = (p for p in snapshots if p != first)
            (restored / latest.name).write_bytes(latest.read_bytes())
            with patch.dict(os.environ, CI_SMOKE_CACHE_DIR=str(restored)):
                self.assertIn("257 reused, 0 to run", run("restored", cases[::-1]))
                report = json.loads((self.root / "restored/accuracy/cache/report/reused.json").read_bytes())
                self.assertEqual([r["origin"]["run_id"] for r in report], ["456"] + ["123"] * 256)
                latest_record = json.loads(gzip.decompress(latest.read_bytes()))
                key = report[-1]["key"]
                latest_record["value"][key]["evidence"]["row"]["cpu_cpu_golden_精度通过"] = False
                ResultCache().put(latest_record["key"], latest_record["value"])
                self.assertIn("256 reused, 1 to run", run("bad-evidence", cases))
        self.assertEqual(runs, [list(range(256)), [256], [256], [0]])

    def test_operator_source_scope_includes_shared_and_declared_dependencies(self):
        smoke = self.root / "tests/atk/smoke"
        cases = smoke / "cases"
        for name in ("probe", "common", "sibling", "unused"):
            (cases / name).mkdir(parents=True)
            (cases / name / "executor.py").write_text(name)
        source = self.root / "fla/ops/ascendc/probe"
        source.mkdir(parents=True)
        (source / "kernel.cpp").touch()
        manifest = cases / "probe/suite.json"
        config = dict(source_root="fla/ops/ascendc/probe", cache_reference_dirs=["sibling"])
        manifest.write_text(json.dumps(config))
        with patch.object(atk, "ROOT", smoke):
            previous = atk.operator_sources("probe")
            arch = cases / "probe/arch22"
            arch.mkdir()
            (arch / "cases.json").write_text("[1, 2]")
            (source / "README.md").touch()
            (cases / "unused/executor.py").write_text("unrelated change")
            self.assertEqual(atk.operator_sources("probe"), previous)
            for file in (cases / "probe/executor.py", cases / "sibling/executor.py",
                         cases / "common/executor.py", source / "kernel.cpp"):
                file.write_text("new")
                current = atk.operator_sources("probe")
                self.assertNotEqual(current, previous)
                previous = current
            del config["cache_reference_dirs"]
            manifest.write_text(json.dumps(config))
            previous = atk.operator_sources("probe")
            (cases / "unused/executor.py").write_text("legacy catalog may import this")
            self.assertNotEqual(atk.operator_sources("probe"), previous)

    @unittest.skipUnless(shutil.which("bash"), "requires the workflow shell")
    def test_workflow_cache_scope_survives_unrelated_target_changes(self):
        workflow = yaml.safe_load((CI.parent / ".github/workflows/ci.yml").read_text(encoding="utf8"))
        step = next(s for s in workflow["jobs"]["ascend-npu"]["steps"] if s.get("id") == "smoke_cache")
        script = step["run"].replace("${{ matrix.platform }}", "a2").replace("${{ runner.arch }}", "ARM64")
        repo = self.root / "repo"
        repo.mkdir()

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

        def commit(path, value):
            file = repo / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(value, encoding="utf8")
            git("add", "--", path)
            git("commit", "-qm", path)
            return git("rev-parse", "HEAD")

        def scope(base):
            out = self.root / "output"
            out.write_text("")
            subprocess.run(["bash", "-c", script], cwd=repo, check=True,
                           env={**os.environ, "GITHUB_OUTPUT": out.as_posix(), "NPU_CI_BASE_SHA": base})
            return out.read_text().strip()

        git("init", "-q")
        git("config", "user.name", "fixture")
        git("config", "user.email", "fixture@example.org")
        base = commit("ci/run_checks.sh", "baseline")
        head = commit("tests/atk/smoke/executor.py", "PR implementation")
        initial = scope(base)
        self.assertRegex(initial, r"^prefix=npu-smoke-v3-a2-ARM64-[a-f0-9]{64}-$")
        git("checkout", "--detach", "-q", base)
        newer_base = commit("tests/atk/chunk_kda_fwd/legacy.py", "landed independently")
        git("merge", "--no-ff", "-qm", "merge PR for testing", head)
        self.assertEqual(scope(newer_base), initial)
        commit("tests/atk/smoke/cases/probe/arch22/cases.json", "new cases")
        self.assertEqual(scope(newer_base), initial)
        commit("ci/run_ci_container.sh", "different executable inputs")
        self.assertNotEqual(scope(newer_base), initial)

    def test_same_case_in_one_platform_file_runs_in_both_modes(self):
        case = dict(id=90, name="probe", api_type="fla_smoke", default_seed=15)
        observed = []
        with patch.object(atk.subprocess, "run") as run, patch.object(atk, "check_report"):
            for mode in (None, "opt"):
                suite = dict(op="chunk_fwd_o", platform="A5", group="common" if mode is None else mode)
                if mode:
                    suite["mode"] = mode
                atk.run_suite(suite, [case], self.root, 0)
                command = run.call_args.args[0]
                env = run.call_args.kwargs["env"]
                self.assertEqual(json.loads(Path(command[command.index("-c") + 1]).read_bytes()), [case])
                self.assertEqual(json.loads(env["FLA_ATK_SUITE"]), suite)
                observed.append((env.get("CHUNK_FWD_O_A5_OPT"), atk.digest([suite, case])))
        self.assertEqual([flag for flag, key in observed], [None, "1"])
        self.assertNotEqual(observed[0][1], observed[1][1])
