"""Drive the Daily retry through the real ATK report checks, without an NPU."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import regression


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("atk_runner", ROOT / "tests/atk/smoke/run.py")
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


class AccuracyRetryTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.suite = dict(op="example", group="boundaries")
        self.cases = [dict(id=i, name=f"case{i}", standard={"acc": smoke.STANDARD}) for i in range(25)]
        self.calls = []
        self.outcomes = []

    def run_suite(self, suite, cases, output, device):
        self.calls.append((device, cases))
        outcome = self.outcomes.pop(0)
        folder = output / suite["group"]
        report = folder / "atk_output/run/report/accuracy.json"
        report.parent.mkdir(parents=True)
        if outcome == "runtime":
            raise RuntimeError("device error")
        events = [json.dumps([c["id"], c["name"], [[[2], "float32"]]]) for c in cases]
        for role in ("dut", "low", "high"):
            (folder / f"events.{role}").write_text("\n".join(events))
        rows = []
        for c in cases:
            passed = c["id"] not in outcome
            metric = {"filename": "output_0.pt", "result": passed, "new_benchmark_indicate": {"ratio": 1}}
            rows.append({"用例json信息": c, "cpu_cpu_golden_精度通过": passed, "精度详情": {"cpu": [metric]}})
        if "missing" in outcome:
            rows.pop()
        if "invalid" in outcome:
            rows[0]["精度详情"] = {}
        report.write_text(json.dumps({"statistic": rows}))
        if suite.get("verify_saved_outputs"):
            (folder / "atk_output/run/output").mkdir()
        return smoke.check_report(folder, cases, verify_saved_outputs=suite.get("verify_saved_outputs", False))

    def run_daily(self, *outcomes, channel="daily"):
        self.outcomes = list(outcomes)
        meta = dict(channel=channel, target="A5", version="test", runner="runner",
                    sha="a"*40, tests="b"*40, wheel="package.whl", sha256="hash")
        with patch.object(regression, "enabled_groups", return_value=[(self.suite, self.cases)]), \
                patch.object(smoke, "run_suite", self.run_suite):
            status = regression.run(smoke, meta, self.root, 1)
        self.assertEqual(len(self.calls), len(outcomes))
        return status

    def test_retries_exact_failures_including_those_after_log_limit(self):
        self.assertEqual(self.run_daily(set(range(2, 25)), set()), 0)
        (device, original), (retry_device, retried) = self.calls
        self.assertEqual((retry_device, retried), (device, original[2:]))
        dest = self.root / "example/boundaries"
        self.assertTrue((dest / "failure.log").is_file())
        for attempt in (dest, dest / "retry"):
            self.assertTrue((attempt / "atk_output/run/report/accuracy.json").is_file())
        row, = json.loads((self.root / "results.json").read_bytes())["results"]
        self.assertEqual((row["cases"], row["dut"], row["retry"]["dut"]), (25, 25, 23))
        self.assertIn("23 failed", row["first_error"])
        self.assertIn("25/25", (self.root / "summary.md").read_text(encoding="utf8"))

    def test_second_failure_is_final(self):
        self.assertEqual(self.run_daily({1, 3}, {3}), 1)
        self.assertTrue((self.root / "example/boundaries/retry/failure.log").is_file())

    def test_missing_retry_report_is_final(self):
        self.assertEqual(self.run_daily({1}, {"missing"}), 1)

    def test_missing_initial_case_cannot_be_hidden_by_retry(self):
        self.assertEqual(self.run_daily({1, "missing"}), 1)

    def test_invalid_metrics_cannot_be_hidden_by_retry(self):
        self.assertEqual(self.run_daily({1, "invalid"}), 1)

    def test_runtime_error_does_not_retry(self):
        self.assertEqual(self.run_daily("runtime"), 1)

    def test_release_keeps_first_verdict(self):
        self.assertEqual(self.run_daily({1}, channel="release"), 1)

    def test_saved_and_report_failures_are_combined_once(self):
        self.suite["verify_saved_outputs"] = True
        checked = []

        def verify(root, cases, records):
            checked.append([case["id"] for case in cases])
            self.assertEqual(len(cases), len(records))
            return {1, 2} if len(checked) == 1 else set()

        with patch.dict(sys.modules, {"saved_outputs": SimpleNamespace(failed_output_ids=verify)}):
            self.assertEqual(self.run_daily({1, 3}, set()), 0)
        self.assertEqual(checked, [list(range(25)), [1, 2, 3]])

    def test_missing_tensor_blocks_partial_retry(self):
        self.suite["verify_saved_outputs"] = True

        def incomplete(*args):
            raise ValueError("Incomplete saved ATK outputs")

        with patch.dict(sys.modules, {"saved_outputs": SimpleNamespace(failed_output_ids=incomplete)}):
            self.assertEqual(self.run_daily({1}), 1)

    def test_first_pass_does_not_retry(self):
        self.assertEqual(self.run_daily(set()), 0)
