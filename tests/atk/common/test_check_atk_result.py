"""Regression tests for evidence ownership and complete RecoverSSM memcheck runs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from openpyxl import Workbook

from check_atk_result import verify_case_rows, verify_scanner


OP = "kda_recoverssm_commit_compact_fused"
KERNEL = "KdaRecoverssmCommitCompactFused_fixture"
START = f"[mssanitizer] Start memcheck sanitizer on kernel {KERNEL}\n"
END = f"[mssanitizer] Sanitizer finished on kernel {KERNEL}. No error detected.\n"


class ScannerEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cases = self.root / "cases.json"
        self.cases.write_text(json.dumps([{"id": i} for i in range(32)]))

    def check(self, log, ids=range(32), start=None, end=None, status="SUCCESS", memcheck=True):
        book = Workbook()
        sheet = book.active
        sheet.title = "statistic"
        sheet.append(["编号", "运行结果", "npu_npu_dut_内存检测通过"])
        for case in ids:
            sheet.append([case, status, memcheck])
        report = self.root / "run.xlsx"
        book.save(report)
        book.close()
        path = self.root / "scanner.log"
        path.write_text(log, encoding="utf-8")
        verify_scanner(path, "memcheck", self.cases, start, end, OP, report)

    def test_stage_must_cover_selected_cases(self):
        report = self.root / "stage.xlsx"
        for stage, flag in (("accuracy", "cpu_精度通过"), ("determinism", "确定性计算结果"),
                            ("performance", None)):
            for ids, start, end, success in (([2], None, None, False), ([2], 2, 3, True),
                                              ([2, 2], 2, 4, False), ([2, 3], 2, 4, True)):
                book = Workbook()
                sheet = book.active
                sheet.title = "statistic"
                sheet.append(["编号", "运行结果"] + ([flag] if flag else []))
                for case_id in ids:
                    sheet.append([case_id, "SUCCESS"] + ([True] if flag else []))
                book.save(report)
                book.close()
                with self.subTest(stage=stage, ids=ids, start=start):
                    if success:
                        self.assertEqual(verify_case_rows(stage, self.cases, start, end, report), len(ids))
                    else:
                        with self.assertRaises(ValueError):
                            verify_case_rows(stage, self.cases, start, end, report)

    def test_standalone_required_report_uses_frozen_cases(self):
        folder = self.root / "perf" / "atk_output" / f"atk_{OP}_perf_fixture" / "report"
        folder.mkdir(parents=True)
        book = Workbook()
        sheet = book.active
        sheet.title = "statistic"
        sheet.append(["编号", "运行结果"])
        sheet.append([0, "SUCCESS"])
        book.save(folder / "one.xlsx")
        book.close()
        cmd = [sys.executable, str(Path(__file__).with_name("check_atk_result.py")), "--op", OP,
               "--output-root", str(self.root), "--type", "performance", "--require-report"]
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)
        self.assertEqual(subprocess.run(cmd + ["--case-start", "0", "--case-end", "1"], capture_output=True).returncode, 0)

    def test_complete_and_slice(self):
        self.check((START + END) * 32)
        self.check((START + END) * 3, range(2, 5), 2, 5)

    def test_interrupted_misattributed_or_failed_scans(self):
        complete = (START + END) * 32
        for log in ("", START, END, START + END + START, complete.replace("memcheck", "racecheck"),
                    (START + END) * 31, complete + "====== ERROR: failure\n"):
            with self.subTest(log=log[:90]), self.assertRaises(ValueError):
                self.check(log)
        for status, flag in (("FAILED", True), ("SUCCESS", False), ("SUCCESS", None)):
            with self.subTest(status=status, flag=flag), self.assertRaises(ValueError):
                self.check(complete, status=status, memcheck=flag)
        with self.assertRaises(ValueError):
            self.check(complete, [0] * 32)

    @unittest.skipUnless(os.name == "posix", "ATK runner uses Bash")
    def test_second_run_cannot_borrow_first_performance_report(self):
        # The stub writes a valid report only on its first invocation.
        stub = self.root / "atk"
        stub.write_text("""#!/usr/bin/env bash
if [[ $1 == --version ]]; then echo 99.0.0; exit 0; fi
while [[ $# -gt 0 && $1 != --output_path ]]; do shift; done
if [[ -z ${CREATE_REPORT:-} ]]; then exit 0; fi
out="$2/atk_output/atk_kda_recoverssm_commit_compact_fused_perf_fixture/report"
mkdir -p "$out"
cp "$FIXTURE" "$out/perf.xlsx"
""")
        stub.chmod(0o755)
        book = Workbook()
        book.active.title = "statistic"
        book.active.append(["编号", "运行结果"])
        book.active.append([0, "SUCCESS"])
        book.active.append([1, "SUCCESS"])
        fixture = self.root / "fixture.xlsx"
        book.save(fixture)
        book.close()
        runner = Path(__file__).resolve().parents[1] / "run_test_cpu.sh"
        cmd = ["bash", str(runner), "-op=" + OP, "-soc=ascend910b", "-scope=performance"]
        output = self.root / "results"
        env = dict(os.environ, PATH=str(self.root) + ":" + os.environ["PATH"],
                   ATK_OUTPUT_ROOT=str(output), FIXTURE=str(fixture), CREATE_REPORT="1")
        first = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        del env["CREATE_REPORT"]
        second = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("未找到报告", second.stdout)
        self.assertEqual(len(list(output.glob("run.*"))), 2)


if __name__ == "__main__":
    unittest.main()
