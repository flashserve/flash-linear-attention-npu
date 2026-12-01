"""Cross-PR reuse of complete ATK operator results and invalid cache fallbacks."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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

        with patch.object(atk.subprocess, "run", side_effect=execute):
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

        self.assertEqual(runs[:2], runs[2:4])
        self.assertEqual(runs[0], {0: 0, 1: 2})
        self.assertTrue(all(0 < value < 2**31 for value in runs[1].values()))
        self.assertEqual(runs[4], runs[0])
        self.assertEqual(runs[5:7], [{0: 0, 1: 99}, runs[1]])
        self.assertEqual(runs[7], {**runs[5], **runs[6]})
        reused = json.loads((hit / "second/cache/report/reused.json").read_bytes())
        self.assertEqual([row["id"] for row in reused], [2, 3])
        self.assertEqual(reused[0]["origin"]["run_id"], "123")
        self.assertTrue(reused[0]["evidence"]["row"]["cpu_cpu_golden_精度通过"])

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
                observed.append((env.get("CHUNK_FWD_O_A5_OPT"), ResultCache().key("atk-operator-v1", [(suite, [case])])))
        self.assertEqual([flag for flag, key in observed], [None, "1"])
        self.assertNotEqual(observed[0][1], observed[1][1])
