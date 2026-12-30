import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import regression
import wheel_contract


class DailySmokeTests(unittest.TestCase):
    def test_daily_balances_long_suites_and_uses_platform_median_for_new_groups(self):
        groups = [({"group": name}, [name]) for name in ("short", "new", "long", "medium")]
        batches = regression.balance_groups(groups, 2, {"short": 1, "long": 10, "medium": 5})
        self.assertEqual([[s["group"] for s, _ in batch] for batch in batches],
                         [["long", "short"], ["new", "medium"]])
        for devices in range(1, 9):
            batches = regression.balance_groups(groups, devices, {})
            self.assertEqual(len(batches), devices)
            self.assertCountEqual([s["group"] for batch in batches for s, _ in batch],
                                  [s["group"] for s, _ in groups])
        with self.assertRaises(ValueError):
            regression.balance_groups(groups, 0, {})

    def test_daily_uses_separate_platform_timings_and_release_keeps_round_robin(self):
        history = json.loads(Path(regression.__file__).with_name("atk_group_durations.json").read_bytes())
        for target in ("A2", "A5"):
            records = history[target]
            self.assertTrue(all(t > 0 for t in records.values()))
            names = sorted(records, key=records.get)
            groups = [(dict(group=k, op="op"), [k]) for k in [names[0], names[-1], names[-2]]]
            for channel in ("daily", "release"):
                def execute(smoke, group, device, reports):
                    return dict(op="op", group=group[0]["group"], cases=1, error="", dut=1, device=device)

                meta = dict(target=target, version="1", runner="r", channel=channel, tests="test",
                            wheel="test.whl", sha="sha", sha256="hash")
                with patch.object(regression, "enabled_groups", return_value=groups), \
                        patch.object(regression, "execute", side_effect=execute):
                    self.assertEqual(regression.run(None, meta, self.root, 2), 0)
                rows = json.loads((self.root / "results.json").read_bytes())["results"]
                devices = {r["group"]: r["device"] for r in rows}
                self.assertEqual(len(devices), 3)
                self.assertEqual(devices[names[-1]], 0 if channel == "daily" else 1)
                self.assertNotEqual(devices[names[-1]], devices[names[-2]])

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.plan = {"schema": "fla-npu-daily-plan-v1", "date": "20261214",
                     "channel": "daily", "cann": {"version": "9.3.0"},
                     "branches": [{"branch": "main", "sha": "a"*40},
                                  {"branch": "v26.11.0", "sha": "b"*40}]}

    def build(self, arch="arm", branch="main"):
        soc = wheel_contract.TARGETS[arch][0]
        row, = (r for r in wheel_contract.expected_rows(self.plan) if (r["arch"], r["branch"], r["soc"])
                == (arch, branch, soc))
        out = self.root / "out/daily" / branch
        name = wheel_contract.wheel_name(row["package"], branch, row["date"], row["sha"], row["wheel_arch"])
        wheel = out / "wheels" / f"{soc}-{arch}" / name
        wheel.parent.mkdir(parents=True)
        wheel.write_bytes(b"test-wheel")
        receipt = dict(arch=arch, wheel=name, status="success", sha256=hashlib.sha256(b"test-wheel").hexdigest(),
                       channel="daily", cann_version="9.3.0", image_id="sha256:" + "c"*64)
        result = dict(arch=arch, soc=soc, status="success", wheels=[name], cpu_install_checks=[receipt])
        manifest = dict(image="sha256:" + "c"*64, branch=branch, daily_date=row["date"], daily_run_id="42-1", build_type="daily",
                        head_sha=row["sha"], package_version=row["version"], results=[result])
        (out / "manifest.json").write_text(json.dumps(manifest))
        return wheel

    def test_one_native_wheel_per_version_and_platform(self):
        for arch, tier, suffix in (("arm", "A2", "aarch64"), ("x86", "A5", "x86_64")):
            for branch in ("main", "v26.11.0"):
                wheel = self.build(arch, branch)
                path, meta = regression.local_wheel(self.root, self.plan, branch, arch, "42-1")
                self.assertEqual(path, wheel)
                self.assertEqual(meta["target"], tier)
                self.assertIn(f"_{tier.lower()}-", path.name)
                self.assertTrue(path.name.endswith(f"_{suffix}.whl"))

    def test_new_attempt_cannot_smoke_previous_build(self):
        self.build()
        env = dict(FLA_PKG_RUN_ROOT=str(self.root), REPORTS=str(self.root), DAILY_ARCH="arm",
                   DAILY_BRANCH="main", PLAN_JSON=json.dumps(self.plan), RUNNER_NAME="arm-runner",
                   GITHUB_SHA="a"*40, GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="2", FLA_DAILY_RUN_ID="42-2")
        with patch.dict(os.environ, env), patch.object(sys, "argv", ["regression.py", "prepare"]), \
                patch.object(regression.platform, "machine", return_value="aarch64"):
            with self.assertRaisesRegex(ValueError, "42-2, found 42-1"):
                regression.main()
            self.assertFalse((self.root / "wheel.json").exists())
            os.environ["FLA_DAILY_RUN_ID"] = "42-1"
            self.assertEqual(regression.main(), 0)
            self.assertEqual(json.loads((self.root / "wheel.json").read_bytes())["build_id"], "42-1")

    def test_local_wheel_checks_full_commit_and_bytes(self):
        wheel = self.build()
        args = (self.root, self.plan, "main", "arm")
        with self.assertRaisesRegex(ValueError, "workflow run"):
            regression.local_wheel(*args, "43-1")
        regression.local_wheel(*args, "42-1")
        self.plan["branches"][0]["sha"] = "a"*7 + "b"*33
        with self.assertRaisesRegex(ValueError, "planned version"):
            regression.local_wheel(*args, "42-1")
        self.plan["branches"][0]["sha"] = "a"*40
        wheel.write_bytes(b"wrong-data")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            regression.local_wheel(*args, "42-1")

    def test_failed_or_missing_cpu_gate_rejected(self):
        manifest = self.build().parents[2] / "manifest.json"
        data = json.loads(manifest.read_bytes())
        checks = data["results"][0]["cpu_install_checks"]
        checks[0]["status"] = "failed"
        for rows in (checks, []):
            data["results"][0]["cpu_install_checks"] = rows
            manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                regression.local_wheel(self.root, self.plan, "main", "arm", "42-1")

    def test_cpu_check_from_a_different_environment_is_rejected(self):
        manifest = self.build().parents[2] / "manifest.json"
        data = json.loads(manifest.read_bytes())
        receipt, = data["results"][0]["cpu_install_checks"]
        for field, value in (("channel", "release"), ("cann_version", "9.2.1"), ("image_id", "another")):
            with self.subTest(field=field), patch.dict(receipt, {field: value}):
                manifest.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "CPU install environment"):
                    regression.local_wheel(self.root, self.plan, "main", "arm", "42-1")

    def test_failure_does_not_stop_remaining_groups_or_upload_tensors(self):
        entries = [dict(op="first", platform="A2"), dict(op="disabled", platform="A2", ci_enabled=False),
                   dict(op="other", platform="A5"), dict(op="last", platform="A2")]
        executed = []

        def run_suite(suite, cases, path, device):
            executed.append(suite["op"])
            group = path / suite["group"]
            group.mkdir()
            (group / "atk.log").write_text("log")
            (group / "events.dut").write_text("record\n")
            (group / "tensor.bin").write_bytes(b"data")
            if suite["op"] == "first":
                raise ValueError("failed | case 17")

        smoke = SimpleNamespace(load_catalog=lambda: ({}, entries),
                                groups_for=lambda e: [(dict(e, group="one"), [{"id": 17}])],
                                seeded_case=lambda op, case: case, run_suite=run_suite)
        meta = dict(target="A2", version="version", runner="runner", sha="a"*40, tests="b"*40,
                    wheel="package.whl", sha256="hash")
        self.assertEqual(regression.run(smoke, meta, self.root, 1), 1)
        self.assertEqual(executed, ["first", "last"])
        self.assertTrue((self.root / "first/one/failure.log").is_file())
        self.assertTrue((self.root / "last/one/atk.log").is_file())
        self.assertFalse(list(self.root.rglob("*.bin")))
        summary = (self.root / "summary.md").read_text(encoding="utf8")
        self.assertIn("1/2", summary)
        self.assertIn("case 17", summary)
        self.assertEqual(len(json.loads((self.root / "results.json").read_bytes())["results"]), 2)

    def test_no_enabled_groups_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "No enabled cases"):
            regression.enabled_groups(SimpleNamespace(load_catalog=lambda: ({}, [])), "A5")

    def test_each_group_runs_once_across_all_selected_devices(self):
        groups = [(dict(op="op", group=str(i)), [{}]) for i in range(19)]
        meta = dict(target="A5", version="v", runner="runner", sha="a"*40, tests="b"*40,
                    wheel="package.whl", sha256="hash")

        def execute(smoke, group, device, reports):
            return dict(group[0], device=device, cases=1, dut=1, error="")

        with patch.object(regression, "enabled_groups", return_value=groups), \
                patch.object(regression, "execute", side_effect=execute):
            self.assertEqual(regression.run(None, meta, self.root, 8), 0)
        results = json.loads((self.root / "results.json").read_bytes())["results"]
        self.assertCountEqual([r["group"] for r in results], [str(i) for i in range(19)])
        self.assertEqual({r["device"] for r in results}, set(range(8)))

    @unittest.skipUnless(sys.platform == "linux", "Linux runner device policy")
    def test_both_platforms_lock_all_usable_cards_and_skip_failed_rechecks(self):
        import fcntl

        (self.root / "ci").mkdir()
        (self.root / "ci/atk_release.py").touch()
        (self.root / "ci/detect_npu.sh").write_text("""\
if [[ $1 == --candidates ]]; then echo '0 1 2 3 4 5 6 7 8'; exit; fi
if [[ $2 == 7 ]]; then exit 2; fi
if [[ $2 == 1 ]]; then echo NPU_SOC=other
elif [[ $DAILY_ARCH == arm ]]; then echo NPU_SOC=ascend910b
else echo NPU_SOC=ascend950; fi
echo NPU_SELECTED_FREE=$(( $2 != 4 ))
case $2 in
    0) echo NPU_SELECTED_HEALTH=Alarm ;;
    5) echo NPU_SELECTED_HEALTH=OK ;;
    *) echo NPU_SELECTED_HEALTH=Warning ;;
esac
""")
        for name, body in (("python3", "echo /tmp/wheel.whl"),
                           ("docker", 'if [[ "$1" == run ]]; then printf "%s\\n" "$@" > devices; fi')):
            stub = self.root / name
            stub.write_text("#!/bin/bash\n" + body + "\n")
            stub.chmod(0o755)
        for host, arch, atk in (("fla-npu-a2-179-183-5-2", "arm", "1"),
                                ("fla-npu-a5-179-228-2-2", "x86", "1"),
                                ("fla-npu-a5-179-228-2-2", "x86", "0")):
            expected = ["2", "3", "5", "8"] if atk == "1" else ["2"]
            env = dict(os.environ, RUNNER_NAME=host, DAILY_ARCH=arch, GITHUB_RUN_ID="1", RUN_ATK=atk,
                       REPORTS=str(self.root / host), CI_CACHE_ROOT=str(self.root),
                       CI_NPU_LOCK_DIR=str(self.root), PATH=f"{self.root}:{os.environ['PATH']}")
            script = (Path(__file__).resolve().parents[1] / "run_regression.sh")
            with (self.root / "fla-npu-ci-npu-6.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                subprocess.run(["bash", script], cwd=self.root, env=env, check=True, timeout=10)
            args = (self.root / "devices").read_text().splitlines()
            (self.root / "devices").unlink()
            self.assertEqual([p for p in args if p.startswith("/dev/davinci") and p[-1].isdigit()],
                             ["/dev/davinci" + id_ for id_ in expected])
            self.assertEqual(args[args.index("inside") + 1], str(len(expected)))
            self.assertNotIn("--privileged", args)
            self.assertEqual(args[args.index("--network")+1], "none")

    @unittest.skipUnless(sys.platform == "linux", "Linux runner ATK preparation")
    def test_atk_repair_precedes_device_lock_and_cleans_up_on_failure(self):
        (self.root / "ci").mkdir()
        (self.root / "ci/atk_release.py").touch()
        (self.root / "ci/detect_npu.sh").write_text("""\
echo detect >> calls
if [[ $1 == --candidates ]]; then echo 0; exit; fi
echo NPU_SOC=ascend950
echo NPU_SELECTED_FREE=1
echo NPU_SELECTED_HEALTH=OK
""")
        docker = """\
echo "$*" >> calls
case "$1 $2" in
    'image inspect') echo sha256:test ;;
    'run --rm')
        case "$*" in
            *'--install'*) exit "$INSTALL_RC" ;;
            *'--name '*) exit 0 ;;
            *) exit 1 ;;
        esac ;;
esac
"""
        for name, body in (("docker", docker), ("python3", "echo /tmp/wheel.whl")):
            stub = self.root / name
            stub.write_text("#!/bin/bash\n" + body)
            stub.chmod(0o755)
        script = (Path(__file__).resolve().parents[1] / "run_regression.sh")
        for rc in (1, 0):
            env = dict(os.environ, DAILY_ARCH="x86", GITHUB_RUN_ID="42", RUNNER_NAME="x86-runner",
                       REPORTS=str(self.root / "reports"), CI_CACHE_ROOT=str(self.root),
                       CI_NPU_LOCK_DIR=str(self.root), RUNNER_TEMP=str(self.root), INSTALL_RC=str(rc),
                       PATH=f"{self.root}:{os.environ['PATH']}")
            log = self.root / "calls"
            log.write_text("")
            result = subprocess.run(["bash", script], cwd=self.root, env=env, timeout=10)
            self.assertEqual(result.returncode, rc)
            calls = log.read_text()
            self.assertIn("--install", calls)
            installer = next(line for line in calls.splitlines() if '--network host' in line)
            directory = installer.split('-v ')[1].split(':/opt/daily-atk')[0]
            self.assertEqual(Path(directory).parent, self.root)
            self.assertFalse(Path(directory).exists())
            self.assertIn('--user', installer)
            if rc:
                self.assertNotIn("detect", calls)
                self.assertNotIn("--device", calls)
            else:
                self.assertLess(calls.index("--install"), calls.index("detect"))
                smoke = calls.split("--name ")[1]
                self.assertIn("--network none", smoke)
                self.assertIn(directory + ":/opt/daily-atk:ro", smoke)

    @unittest.skipUnless(sys.platform == "linux", "Linux runner device policy")
    def test_busy_cards_only_fail_smoke(self):
        (self.root / "ci").mkdir()
        (self.root / "ci/atk_release.py").touch()
        (self.root / "ci/detect_npu.sh").write_text(
            "if [[ $1 == --candidates ]]; then echo '3 4'; else echo NPU_SELECTED_FREE=0; fi\n")
        for name, body in (("python3", "echo /tmp/wheel.whl"), ("sleep", "exit 0"),
                           ("docker", 'echo "$*" >> calls; echo sha256:test')):
            stub = self.root / name
            stub.write_text("#!/bin/bash\n" + body)
            stub.chmod(0o755)
        env = dict(os.environ, DAILY_ARCH="arm", RUNNER_NAME="fla-npu-a2-179-183-5-2",
                   REPORTS=str(self.root / "report"), CI_NPU_LOCK_DIR=str(self.root),
                   GITHUB_RUN_ID="1", PATH=f"{self.root}:{os.environ['PATH']}")
        result = subprocess.run(["bash", (Path(__file__).resolve().parents[1] / "run_regression.sh")],
                                cwd=self.root, env=env, timeout=10, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("No idle ascend910b device", result.stdout)
        self.assertNotIn("--device", (self.root / "calls").read_text())
