"""Offline contracts for the common Daily and Release Actions path."""
import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import build_env
import build_wheels
import finalize_daily
import package_plan as ci
import pipeline
import regression as smoke
import obs_publish as obs
import upload_plan
import wheel_contract as wheels

MONDAY = dt.date(2026, 12, 14)
SHA = "a" * 40
SETTINGS = {"RELEASE_ENABLED": "true", "RELEASE_VERSION": "26.11.0"}
REF = {"ref": "refs/heads/v26.11.0", "object": {"type": "commit", "sha": SHA}}


def daily(day, *args):
    return {"date": day.strftime("%Y%m%d"), "schema": ci.SCHEMA,
            "cann": {"version": "9.3.0"},
            "branches": [{"branch": "main", "sha": SHA}]}


def release():
    with patch.object(ci, "request_json", return_value=REF) as get, \
            patch.object(ci, "resolve_snapshot", return_value={"version": "9.3.0"}) as snapshot:
        plan = ci.workflow_plan("release", "workflow_dispatch", SETTINGS, MONDAY)
        snapshot.assert_called_once_with()
        assert plan["cann"] == snapshot.return_value
        assert get.call_args.args[0].endswith("/git/ref/heads/v26.11.0")
    return plan


@patch.object(ci, "resolve_snapshot", new=lambda: {"version": "9.3.0"})
class TriggerTests(unittest.TestCase):
    def test_daily_scopes_and_empty_version_plan(self):
        env = {"DAILY_MODEL_WEEKDAY": "1"}
        with patch.object(ci, "has_formal_release", side_effect=lambda b, *_: (b != "v26.12.0", "")), \
                patch.object(ci, "resolve_commit", return_value=SHA):
            version = ci.workflow_plan("daily", "workflow_dispatch", env, MONDAY)
            self.assertEqual([r["branch"] for r in version["branches"]], ["v26.12.0"])
            self.assertTrue(version["run_models"])
        with patch.object(ci, "resolve_commit", return_value=SHA):
            main = ci.workflow_plan("daily", "workflow_dispatch", dict(env, DAILY_SCOPE="main"), MONDAY)
        self.assertEqual([r["branch"] for r in main["branches"]], ["main"])
        self.assertFalse(main["run_models"])
        self.assertEqual(len(wheels.expected_rows(main)), 6)
        self.assertFalse(list(finalize_daily.candidates(main)))
        with patch.object(ci, "has_formal_release", return_value=(True, "")):
            empty = ci.workflow_plan("daily", "workflow_dispatch", {}, MONDAY)
            self.assertEqual(ci.build_matrix(empty)["include"], [])
            self.assertNotIn("cann", empty)
        with self.assertRaises(ValueError):
            ci.workflow_plan("daily", "workflow_dispatch", {"DAILY_SCOPE": "both"}, MONDAY)

    def test_helper_eligibility_and_fallback(self):
        labels = [{"name": n} for n in ("Linux", "ARM64", "self-hosted", ci.ARM_A5_RUNNER)]
        runner = dict(name=ci.ARM_A5_RUNNER, labels=labels, status="online", busy=False)
        with patch.object(ci, "request_json", return_value={"runners": [runner]}):
            with patch.object(ci, "resolve_commit", return_value=SHA):
                env = {"DAILY_SCOPE": "main", "DAILY_RUNNER_READ_TOKEN": "token"}
                plan = ci.workflow_plan("daily", "workflow_dispatch", env, MONDAY)
            self.assertTrue(plan["split_arm"])
            self.assertEqual({job["runner"] for job in ci.build_matrix(plan)["include"]},
                             {*ci.DEFAULT_RUNNERS.values(), ci.ARM_A5_RUNNER})
        for change in [dict(busy=True), dict(status="offline"), dict(labels=labels[:-1]), dict(name="other")]:
            with self.subTest(change=change), patch.object(ci, "request_json",
                                                         return_value={"runners": [dict(runner, **change)]}):
                self.assertFalse(ci.arm_helper_available("token"))
        with patch.object(ci, "request_json", side_effect=RuntimeError("HTTP 403")):
            self.assertFalse(ci.arm_helper_available("token"))
        self.assertFalse(ci.arm_helper_available(""))

    @patch.object(ci, "build_plan", side_effect=daily)
    def test_one_model_day_or_disabled(self, build):
        for weekday in range(8):
            env = {"DAILY_MODEL_WEEKDAY": str(weekday)}
            plans = [ci.workflow_plan("daily", "schedule", env, MONDAY + dt.timedelta(days=i)) for i in range(7)]
            self.assertEqual([i for i, plan in enumerate(plans, 1) if plan["run_models"]],
                             [weekday] if weekday else [])
            self.assertTrue(all(len(wheels.expected_rows(p)) == 6 for p in plans))
        self.assertFalse(ci.workflow_plan("daily", "schedule", {}, MONDAY)["run_models"])
        with self.assertRaises(ValueError):
            ci.workflow_plan("daily", "push", {}, MONDAY)

    @patch.object(ci, "build_plan", side_effect=daily)
    def test_manual_daily_reuses_scheduled_plan_even_when_timer_is_off(self, build):
        for weekday in ("0", "1", "7"):
            env = {"DAILY_MODEL_WEEKDAY": weekday, "DAILY_MIRROR_SCHEDULE": "enabled"}
            scheduled = ci.workflow_plan("daily", "schedule", env, MONDAY)
            scheduled_call = build.call_args
            env["DAILY_MIRROR_SCHEDULE"] = "disabled"
            manual = ci.workflow_plan("daily", "workflow_dispatch", env, MONDAY)
            self.assertEqual(build.call_args, scheduled_call)
            self.assertEqual(manual, scheduled)
            self.assertEqual(ci.build_matrix(manual), ci.build_matrix(scheduled))

    def test_invalid_configuration_fails_before_network(self):
        with patch.object(ci, "request_json") as request:
            for weekday in ("8", "-1", "Mon", "01"):
                with self.assertRaises(ValueError):
                    ci.workflow_plan("daily", "schedule", {"DAILY_MODEL_WEEKDAY": weekday}, MONDAY)
            for env in ({}, dict(SETTINGS, RELEASE_ENABLED="false"), dict(SETTINGS, RELEASE_VERSION=""),
                        dict(SETTINGS, RELEASE_VERSION="26.11.0.post1"), dict(SETTINGS, RELEASE_VERSION="../main")):
                with self.assertRaises(ValueError):
                    ci.workflow_plan("release", "workflow_dispatch", env, MONDAY)
            with self.assertRaises(ValueError):
                ci.workflow_plan("release", "schedule", SETTINGS, MONDAY)
            request.assert_not_called()

    def test_release_always_runs_models_and_pins_six_wheels(self):
        plan = release()
        self.assertTrue(plan["run_models"])
        rows = wheels.expected_rows(plan)
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r["sha"], r["branch"], r["version"]) for r in rows},
                         {(SHA, "v26.11.0", "26.11.0")})
        for ref in (dict(REF, ref="refs/tags/v26.11.0"), dict(REF, object=dict(type="commit", sha="1234567"))):
            with patch.object(ci, "request_json", return_value=ref), self.assertRaises(ValueError):
                ci.workflow_plan("release", "workflow_dispatch", SETTINGS, MONDAY)

    def test_release_stops_if_the_snapshot_is_unavailable(self):
        with patch.object(ci, "request_json", return_value=REF), \
                patch.object(ci, "resolve_snapshot", side_effect=ValueError("missing toolkit")), \
                self.assertRaisesRegex(ValueError, "missing toolkit"):
            ci.workflow_plan("release", "workflow_dispatch", SETTINGS, MONDAY)

    def test_trigger_modes_and_independent_native_jobs(self):
        import yaml

        workflows = Path(__file__).resolve().parents[3] / ".github/workflows"

        def load(name):
            return yaml.load((workflows / name).read_text(encoding="utf8"), Loader=yaml.BaseLoader)

        for name, channel, switch in [
            ("Nightly-CI-Version-pipeline_fla.yml", "daily", "vars.DAILY_MIRROR_SCHEDULE"),
            ("release.yml", "release", "vars.RELEASE_ENABLED"),
        ]:
            caller = load(name)
            triggers = {"workflow_dispatch": ""}
            if channel == "daily":
                triggers["schedule"] = [{"cron": "0 18 * * *"}]
            self.assertEqual(caller["on"], triggers)
            job, = caller["jobs"].values()
            self.assertEqual(job["uses"], "./.github/workflows/build-regression.yml")
            self.assertEqual(job.get("secrets"), "inherit", name)
            expected_inputs = {"channel": channel}
            if channel == "daily":
                expected_inputs["daily_scope"] = "version"
            self.assertEqual(job["with"], expected_inputs)
            self.assertIn(switch, job["if"])
            self.assertIn("github.ref == 'refs/heads/main'", job["if"])
            if channel == "daily":
                self.assertIn("github.event_name == 'workflow_dispatch' ||", job["if"])
                self.assertIn("github.event_name == 'schedule' && vars.DAILY_MIRROR_SCHEDULE == 'enabled'",
                              job["if"])
        main = load("Nightly-CI-Main-pipeline_fla.yml")
        self.assertEqual(main["on"], {"workflow_dispatch": ""})
        job = main["jobs"]["pipeline"]
        self.assertEqual(job["uses"], "./.github/workflows/build-regression.yml")
        self.assertEqual(job["with"], {"channel": "daily", "daily_scope": "main"})
        self.assertIn("github.ref == 'refs/heads/main'", job["if"])
        shared = load("build-regression.yml")
        self.assertEqual(list(shared["on"]), ["workflow_call"])
        jobs = shared["jobs"]
        self.assertEqual(set(jobs), {"plan", "native", "verdict", "finalize"})
        verdict = jobs["verdict"]
        self.assertEqual(verdict["needs"], ["plan", "native"])
        self.assertIn("inputs.channel == 'daily'", verdict["if"])
        self.assertNotIn("secrets.", str(verdict))
        self.assertNotIn("environment", verdict)
        final = jobs["finalize"]
        self.assertEqual(final["needs"], ["plan", "verdict"])
        self.assertIn("always() && inputs.channel == 'daily'", final["if"])
        self.assertIn("needs.plan.outputs.attempt == github.run_attempt", final["if"])
        self.assertEqual(final["environment"], "daily-mirror")
        self.assertEqual(verdict["steps"][-2]["with"]["pattern"], "daily-${{ github.run_id }}-${{ github.run_attempt }}-*")
        self.assertEqual(verdict["steps"][-1]["run"], "python3 ci/publish/finalize_daily.py decide")
        self.assertEqual(final["runs-on"], jobs["native"]["runs-on"])
        self.assertIn("needs.verdict.outputs.matrix", final["strategy"]["matrix"])
        for stage in [verdict, final]:
            self.assertIn("inputs.daily_scope == 'version'", stage["if"])
        self.assertIn("needs.plan.outputs.has_builds", jobs["native"]["if"])
        self.assertIn("RUNNER_NAME", final["steps"][0]["run"])
        self.assertIn("needs.verdict.outputs.approved", final["steps"][-1]["env"]["APPROVED_JSON"])
        self.assertIn("ci/publish/finalize_daily.py", final["steps"][-1]["run"])
        native = jobs["native"]
        self.assertEqual(native["needs"], "plan")
        self.assertEqual(native["environment"], "daily-mirror")
        self.assertEqual(native["strategy"]["fail-fast"], "false")
        self.assertNotIn("continue-on-error", native)
        first, release_step = [s for s in native["steps"] if "OBS_SECRET_KEY" in s.get("env", {})]
        command = '"$FLA_PKG_RUN_ROOT/venv/bin/python" ci/publish/'
        self.assertEqual(first["run"], command + "daily_steps.py smoke")
        self.assertIn("inputs.channel == 'daily' && inputs.daily_scope == 'version'", first["if"])
        self.assertIn("matrix.platform != 'A5-arm'", first["if"])
        artifact = native["steps"][native["steps"].index(first) + 1]
        self.assertEqual(artifact["uses"], "actions/upload-artifact@v4")
        self.assertIn("!cancelled() && steps.smoke.outputs.planned == 'true'", artifact["if"])
        self.assertEqual(artifact["with"]["name"], "smoke-${{ env.REPORTS }}")
        self.assertEqual(artifact["with"]["path"], "${{ steps.smoke.outputs.state }}/reports")
        finish = native["steps"][native["steps"].index(artifact) + 1]
        self.assertEqual(finish["run"], command + "daily_steps.py finish")
        self.assertIn("!cancelled() && steps.smoke.outputs.state != ''", finish["if"])
        self.assertNotIn("secrets.", str(finish))
        self.assertEqual(release_step["run"], command + "pipeline.py")
        self.assertIn("inputs.channel == 'release' || inputs.daily_scope == 'main'", release_step["if"])
        self.assertIn("matrix.platform == 'A5-arm'", release_step["if"])
        publisher = first["env"]
        self.assertEqual(publisher, release_step["env"])
        for suffix, mirror in (("AK", "OBS_ACCESS_KEY"), ("SK", "OBS_SECRET_KEY")):
            for bucket in ("PACKAGES", "STAGING"):
                key = bucket + "_" + suffix
                self.assertEqual(publisher[key],
                                 "${{ inputs.channel == 'daily' && secrets.CI_ARTIFACTS_" + key + " || '' }}")
            for step_env in (publisher, final["steps"][-1]["env"]):
                self.assertEqual(step_env[mirror], "${{ secrets." + mirror + " }}")
        self.assertNotIn("PACKAGES", str(final))
        self.assertNotIn("STAGING", str(final))
        for plan in (release(), daily(MONDAY)):
            rows = ci.build_matrix(plan)["include"]
            self.assertEqual([(r["arch"], r["platform"]) for r in rows], [("arm", "A2"), ("x86", "A5")])
            self.assertEqual({r["runner"] for r in rows}, set(ci.DEFAULT_RUNNERS.values()))


class PipelineTests(unittest.TestCase):
    def exercise(self, plan, arch, queued, fail=""):
        target = wheels.TARGETS[arch][0]
        branches = [row["branch"] for row in plan["branches"]]
        builds, uploads, tests = [], [], []
        started_upload = threading.Event()
        started_latest = threading.Event()
        early = plan["channel"] == "daily" and "v26.12.0" in branches
        started_test = threading.Event()
        next_build = threading.Event()
        verdicts = []
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp) / "reports"
            env = dict(PLAN_JSON=json.dumps(plan), DAILY_ARCH=arch, REPORTS=str(reports),
                       FLA_PKG_RUN_ROOT=tmp, FLA_DAILY_RUN_ID="42-1", FLA_PKG_DOCKER_IMAGE="img",
                       OBS_ACCESS_KEY="key", OBS_SECRET_KEY="secret", STAGING_AK="stage", STAGING_SK="sk",
                       PACKAGES_AK="packages-ak", PACKAGES_SK="packages-sk")

            def build(repo, root, plan, row, run_id, image, results):
                self.assertNotIn("STAGING_AK", os.environ)
                self.assertNotIn("STAGING_SK", os.environ)
                self.assertNotIn("PACKAGES_AK", os.environ)
                self.assertNotIn("PACKAGES_SK", os.environ)
                self.assertNotIn("OBS_SECRET_KEY", os.environ)
                self.assertNotIn("OBS_ACCESS_KEY", os.environ)
                self.assertEqual((repo.name, row["arch"], run_id), (row["branch"], arch, "42-1"))
                if len(builds) == 1:
                    if early:
                        self.assertEqual(len(verdicts), 1)
                    if fail != "target":
                        if builds[0][0] in queued:
                            self.assertTrue(started_test.wait(5))
                        self.assertTrue(started_upload.wait(5))
                        if plan["channel"] == "daily":
                            self.assertTrue(started_latest.wait(5))
                    next_build.set()
                builds.append((row["branch"], row["soc"]))
                if (fail == "target" and len(builds) == 1) or (fail == "other" and len(builds) == 3):
                    raise RuntimeError("CPU validation failed")
                results.append(row)
                return repo / row["soc"], dict(row, image=image)

            def publish(wheel, info, key, secret, destination, *, packages=None):
                self.assertEqual(packages, ("packages-ak", "packages-sk") if destination == "staging" else None)
                expected = ("stage", "sk") if destination == "staging" else ("key", "secret")
                self.assertEqual((key, secret), expected)
                uploads.append((info["branch"], info["soc"], destination))
                (started_latest if destination == "latest" else started_upload).set()
                # Both first-wheel transfers stay pending until compilation has resumed.
                self.assertTrue(next_build.wait(5))
                if fail == destination and (info["branch"], info["soc"]) == builds[0]:
                    raise RuntimeError("OBS failed")
                return info

            def test(command, *, env, check):
                self.assertTrue(check)
                self.assertEqual(command, ["bash", "ci/publish/run_regression.sh"])
                self.assertNotIn("STAGING_AK", env)
                self.assertNotIn("STAGING_SK", env)
                self.assertNotIn("PACKAGES_AK", env)
                self.assertNotIn("PACKAGES_SK", env)
                self.assertNotIn("OBS_SECRET_KEY", env)
                self.assertNotIn("OBS_ACCESS_KEY", env)
                branch = env["DAILY_BRANCH"]
                self.assertEqual(env["RUN_ATK"], "0" if branch == "main" else "1")
                self.assertEqual(Path(env["REPORTS"]), reports / branch)
                tests.append((branch, env["DAILY_ARCH"]))
                started_test.set()
                if early and branch == "v26.12.0":
                    self.assertTrue(started_upload.wait(5) and started_latest.wait(5))
                    self.assertEqual(builds, [(branch, target)])
                    (reports / branch / "summary.md").write_text("ATK")
                else:
                    self.assertTrue(next_build.wait(5))
                if fail == "regression" and len(tests) == 1:
                    raise subprocess.CalledProcessError(1, command)
                return subprocess.CompletedProcess(command, 0)

            def ready(results):
                self.assertFalse(next_build.is_set())
                verdicts.append(dict(results))
                self.assertEqual(builds, [("v26.12.0", target)] if early else [])
                if early:
                    summary = (reports / "v26.12.0/summary.md").read_text(encoding="utf8")
                    self.assertEqual("未完成" in summary, fail == "target")
                    self.assertEqual(results, {"v26.12.0": fail not in ("target", "regression")})
                    self.assertFalse((reports / "v26.12.0/upload.json").exists())

            with patch.dict(os.environ, env), patch.object(pipeline, "checkout", side_effect=lambda p, sha: p.mkdir()), \
                    patch.object(pipeline, "build_native", side_effect=build), \
                    patch.object(pipeline, "upload", side_effect=publish), \
                    patch.object(pipeline.subprocess, "run", side_effect=test):
                final = pipeline.run(ready if plan["channel"] == "daily" else None)
                self.assertEqual(final, int(bool(fail) and fail != "regression"))
                self.assertEqual(len(verdicts), int(plan["channel"] == "daily"))
            if early:
                self.assertEqual([b for b, _ in builds[:3]], ["v26.12.0"] * 3)
            else:
                self.assertEqual(builds[0], (branches[0], target))
            self.assertCountEqual(builds, [(b, soc) for b in branches for soc in wheels.SOC_TO_PACKAGE])
            rejected = {"target": 0, "other": 2}.get(fail)
            valid = [row for i, row in enumerate(builds) if i != rejected]
            expected = []
            for branch, soc in valid:
                if plan["channel"] == "release":
                    expected.append((branch, soc, "release"))
                else:
                    expected.append((branch, soc, "staging"))
                    expected.append((branch, soc, "latest"))
            self.assertCountEqual(uploads, expected)
            self.assertEqual(tests, [(b, arch) for b in queued if (b, target) in valid])
            if "main" in branches:
                self.assertIn("按计划跳过", (reports / "main/summary.md").read_text(encoding="utf-8"))
            for branch in branches:
                report = json.loads((reports / branch / "upload.json").read_bytes())
                verified = report["verified"]
                if plan["channel"] == "daily":
                    self.assertEqual((report["branch"], report["arch"], report["build_id"]), (branch, arch, "42-1"))
                    self.assertEqual(report["smoke_passed"], branch == "v26.12.0" and (branch, arch) in tests
                                     and not (fail == "regression" and tests[0][0] == branch))
                    self.assertEqual([r["soc"] for r in report["built"]], [soc for b, soc in valid if b == branch])
                else:
                    verified = {"release": verified}
                for dest, receipts in verified.items():
                    expected_socs = [soc for b, soc, d in uploads if b == branch and d == dest
                                     and not (dest == fail and (b, soc) == builds[0])]
                    self.assertEqual([r["soc"] for r in receipts], expected_socs)

    @patch.object(ci, "resolve_snapshot", new=lambda: {"version": "9.3.0"})
    def test_daily_selected_branches_and_release_version_only(self):
        branches = ("main", "v26.10.0", "v26.11.0", "v26.12.0")
        with patch.object(ci, "DEFAULT_BRANCHES", branches), \
                patch.object(ci, "has_formal_release", side_effect=lambda b, *_: (b in branches[1:3], "")), \
                patch.object(ci, "resolve_commit", return_value=SHA):
            plan = ci.workflow_plan("daily", "schedule", {}, MONDAY)
        self.assertEqual([r["branch"] for r in plan["branches"]], ["main", "v26.12.0"])
        for arch in ("arm", "x86"):
            self.exercise(plan, arch, ["v26.12.0"])
            self.exercise(dict(plan, run_models=True), arch, ["v26.12.0", "main"])
            self.exercise(dict(plan, branches=plan["branches"][:1]), arch, [])
            self.exercise(release(), arch, ["v26.11.0"])

    def test_partial_checkout_cannot_build_or_publish(self):
        def partial(repo, sha):
            repo.mkdir()
            raise RuntimeError("incomplete checkout")

        with tempfile.TemporaryDirectory() as tmp:
            env = dict(PLAN_JSON=json.dumps(release()), DAILY_ARCH="arm", FLA_PKG_RUN_ROOT=tmp,
                       REPORTS=tmp, FLA_DAILY_RUN_ID="42-1", FLA_PKG_DOCKER_IMAGE="img")
            with patch.dict(os.environ, env), patch.object(pipeline, "checkout", side_effect=partial) as checkout, \
                    patch.object(pipeline, "build_native") as build, patch.object(pipeline, "upload") as upload, \
                    patch.object(pipeline.subprocess, "run") as test:
                self.assertEqual(pipeline.run(), 1)
                checkout.assert_called_once()
                build.assert_not_called()
                upload.assert_not_called()
                test.assert_not_called()

    def test_independent_failures_do_not_cancel_other_work(self):
        plan = dict(daily(MONDAY), channel="daily")
        plan["branches"].append({"branch": "v26.12.0", "sha": "b" * 40})
        for failure in ("target", "other", "staging", "latest", "regression"):
            with self.subTest(failure=failure):
                self.exercise(plan, "x86", ["v26.12.0"], failure)
                self.exercise(dict(plan, run_models=True), "x86", ["v26.12.0", "main"], failure)

        version_only = dict(plan, branches=plan["branches"][1:])
        for failure in ("staging", "latest", "regression"):
            self.exercise(version_only, "arm", ["v26.12.0"], failure)


@unittest.skipUnless(sys.platform == "linux", "Daily uses Linux runner process and lock semantics")
class DailyStepTests(unittest.TestCase):
    def test_smoke_and_final_steps_report_independent_results(self):
        script = Path(pipeline.__file__).with_name("daily_steps.py")
        for case in ("success", "upload", "regression", "crash"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / script.name).write_bytes(script.read_bytes())
                # A local fixture replaces builds and OBS. Only the test can release the upload.
                (root / "pipeline.py").write_text("""
import os, time
from pathlib import Path

def run(ready):
    report = Path("daily/v26.12.0")
    report.mkdir(parents=True)
    (report / "summary.md").write_text("ATK")
    print("smoke-start")
    ready({"v26.12.0": os.environ["CASE"] != "regression"})
    (report / "building").touch()
    for _ in range(100):
        if Path("release").exists():
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("upload still blocked")
    if os.environ["CASE"] == "crash":
        os._exit(3)
    print("upload-finished")
    return int(os.environ["CASE"] == "upload")
""")
                output = root / "outputs"
                env = dict(os.environ, REPORTS="daily", RUNNER_TEMP=tmp, GITHUB_OUTPUT=str(output),
                           PYTHONPATH=str(script.parent), CASE=case)
                command = [sys.executable, script.name]
                first = subprocess.run(command + ["smoke"], cwd=root, env=env, timeout=7,
                                       capture_output=True, text=True)
                self.assertEqual(first.returncode, int(case == "regression"), first.stderr)
                values = dict(line.split("=", 1) for line in output.read_text().splitlines())
                self.assertEqual(values["planned"], "true")
                state = Path(values["state"])
                self.assertEqual((state / "reports/v26.12.0/summary.md").read_text(), "ATK")
                self.assertFalse((state / "final.json").exists())
                self.assertIn("smoke-start", first.stdout)
                self.assertNotIn("upload-finished", first.stdout)
                (root / "release").touch()
                env.update(DAILY_STATE=values["state"], DAILY_OFFSET=values["offset"])
                final = subprocess.run(command + ["finish"], cwd=root, env=env, timeout=7,
                                       capture_output=True, text=True)
                self.assertEqual(final.returncode, int(case in ("upload", "crash")), final.stderr)
                self.assertNotIn("smoke-start", final.stdout)
                if case == "crash":
                    self.assertIn("worker stopped", final.stderr)
                else:
                    self.assertIn("upload-finished", final.stdout)


class NativeBuildTests(unittest.TestCase):
    def build(self, root, plan, arch, gate_error=False, missing=False, head=SHA, reports=None, slot=None):
        branch = plan["branches"][0]["branch"]
        machine = wheels.ARCH_TO_WHEEL[arch]
        version = plan.get("release_version") or wheels.version_for(branch, plan["date"], SHA)

        def compile_wheel(repo, soc, folder, log, **kwargs):
            if missing and soc == "ascend910_93":
                return []
            name = wheels.wheel_name(wheels.SOC_TO_PACKAGE[soc], branch, plan["date"], SHA,
                                     machine, plan.get("release_version", ""))
            path = folder / name
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("fixture.dist-info/METADATA", f"Version: {version}\n")
            return [path]

        def check(path, cpu, channel, cann_version):
            if gate_error:
                raise RuntimeError("CPU check failed")
            return dict(status="success", wheel=path.name, arch=cpu, sha256=build_env.digest(path),
                        image_id=os.environ["FLA_PKG_DOCKER_IMAGE"], channel=channel, cann_version=cann_version)

        with patch.dict(os.environ), patch.object(build_wheels.platform, "machine", return_value=machine), \
                patch.object(build_wheels.subprocess, "check_output", return_value=head), \
                patch.object(build_wheels, "read_public_version", return_value="26.11.0"), \
                patch.object(build_wheels, "prepare_version_hook"), \
                patch.object(build_wheels, "build_local", side_effect=compile_wheel), \
                patch.object(build_env, "ensure_cpu_install", side_effect=check):
            if reports is not None:
                env = dict(PLAN_JSON=json.dumps(plan), DAILY_ARCH=arch, REPORTS=str(reports),
                           BUILD_SLOT=slot or wheels.TARGETS[arch][1],
                           FLA_PKG_RUN_ROOT=str(root), FLA_DAILY_RUN_ID="42-1",
                           FLA_PKG_DOCKER_IMAGE="sha256:" + "d"*64, GITHUB_OUTPUT=str(root / "output"))
                with patch.object(pipeline, "checkout"), patch.object(pipeline.subprocess, "run"), \
                        patch.object(pipeline, "upload", side_effect=lambda wheel, *a, **kw: wheel.name):
                    with patch.dict(os.environ, env):
                        self.assertEqual(pipeline.run(), 0)
                return
            results = []
            rows = [r for r in wheels.expected_rows(plan) if r["arch"] == arch]
            rows.sort(key=lambda r: r["soc"] != wheels.TARGETS[arch][0])
            for row in rows:
                path, info = build_wheels.build_native(root, root, plan, row, "42-1", "sha256:" + "d"*64, results)
                if len(results) == 1:
                    local, meta = smoke.local_wheel(root, plan, branch, arch, "42-1")
                    self.assertEqual((local, meta["sha256"]), (path, info["sha256"]))

    def test_six_local_wheels_per_version_feed_upload_and_regression(self):
        for plan in (release(), dict(daily(MONDAY), channel="daily", run_models=False)):
            branch = plan["branches"][0]["branch"]
            names = set()
            for arch in wheels.ARCH_TO_WHEEL:
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    self.build(root, plan, arch)
                    args = (root, plan, branch, arch)
                    uploads = wheels.planned_wheels(*args, "42-1")
                    local, meta = smoke.local_wheel(*args, "42-1")
                    self.assertEqual(len(uploads), 3)
                    self.assertIn((local, meta["sha256"]), [(w, i["sha256"]) for w, i in uploads])
                    self.assertEqual(meta["run_models"], plan["run_models"])
                    self.assertEqual(meta["cann_version"], "9.3.0")
                    self.assertEqual(meta["target"], wheels.TARGETS[arch][1])
                    names.update(path.name for path, _ in uploads)
                    with self.assertRaises(ValueError):
                        wheels.planned_wheels(*args, "42-2")
                    local.write_bytes(b"changed")
                    for consumer in (wheels.planned_wheels, smoke.local_wheel):
                        with self.assertRaises(ValueError):
                            consumer(*args, "42-1")
            self.assertEqual(len(names), 6)

    def test_history_rechecks_each_native_manifest_against_cross_runner_approval(self):
        branch = "v26.12.0"
        plan = dict(daily(MONDAY), channel="daily", branches=[dict(branch=branch, sha=SHA)])
        with tempfile.TemporaryDirectory() as tmp, patch.object(finalize_daily, "upload") as upload:
            folder = Path(tmp)
            for arch, (_, platform) in wheels.TARGETS.items():
                root = folder / arch
                root.mkdir()
                reports = folder / f"daily-42-1-{platform}"
                self.build(root, plan, arch, reports=reports)
                built = [info for _, info in wheels.planned_wheels(root, plan, branch, arch, "42-1")]
                report = json.loads((reports / branch / "upload.json").read_bytes())
                self.assertCountEqual(report["built"], built)
                self.assertTrue(report["smoke_passed"])
            approved = finalize_daily.decide(plan, "42-1", folder)
            self.assertEqual(len(approved), 6)
            for arch in wheels.TARGETS:
                with patch.dict(os.environ, FLA_PKG_RUN_ROOT=str(folder / arch),
                                OBS_ACCESS_KEY="ak", OBS_SECRET_KEY="sk"):
                    self.assertEqual(finalize_daily.finalize(plan, "42-1", arch, approved), 0)
            self.assertCountEqual([call.args[0].name for call in upload.call_args_list], approved)
            self.assertTrue(all(call.args[-1] == "history" for call in upload.call_args_list))

    def test_split_builds_and_archive_only_on_the_originating_machine(self):
        for branch in ("v26.12.0", "main"):
            plan = dict(daily(MONDAY), channel="daily", split_arm=True, branches=[dict(branch=branch, sha=SHA)])
            with self.subTest(branch=branch), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                reports = {}
                jobs = ci.build_matrix(plan)["include"]
                self.assertEqual(len(jobs), 3)
                for job in jobs:
                    arch, slot = job["arch"], job["platform"]
                    (root / slot).mkdir()
                    folder = root / f"daily-42-1-{slot}"
                    self.build(root / slot, plan, arch, reports=folder, slot=slot)
                    path = folder / branch / "upload.json"
                    reports[slot] = path
                    report = json.loads(path.read_bytes())
                    self.assertEqual(len(report["built"]), {"A2": 2, "A5": 3, "A5-arm": 1}[slot])
                    self.assertEqual(report["smoke_passed"], branch != "main" and slot != "A5-arm")
                    for destination in ("latest", "staging"):
                        self.assertEqual(len(report["verified"][destination]), len(report["built"]))
                approved = finalize_daily.decide(plan, "42-1", root)
                if branch == "main":
                    self.assertEqual(approved, {})
                    continue
                self.assertEqual(len(approved), 6)
                with patch.object(finalize_daily, "upload") as upload:
                    for job in finalize_daily.archive_matrix(plan, approved)["include"]:
                        slot = job["platform"]
                        with patch.dict(os.environ, FLA_PKG_RUN_ROOT=str(root / slot),
                                        OBS_ACCESS_KEY="ak", OBS_SECRET_KEY="sk"):
                            self.assertEqual(finalize_daily.finalize(plan, "42-1", job["arch"], approved, slot), 0)
                    self.assertCountEqual([call.args[0].name for call in upload.call_args_list], approved)
                for missing, count, remaining in [("A5-arm", 4, {"A2", "A5"}), ("A2", 2, {"A5-arm", "A5"}),
                                                   ("A5", 0, set())]:
                    content = reports[missing].read_bytes()
                    reports[missing].unlink()
                    partial = finalize_daily.decide(plan, "42-1", root)
                    self.assertEqual(len(partial), count)
                    matrix = finalize_daily.archive_matrix(plan, partial)["include"]
                    self.assertEqual({job["platform"] for job in matrix}, remaining)
                    reports[missing].write_bytes(content)

    def test_invalid_wheel_never_enters_the_manifest(self):
        for options in (dict(missing=True), dict(gate_error=True), dict(head="b" * 40)):
            with self.subTest(**options), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with self.assertRaises((RuntimeError, ValueError)):
                    self.build(root, release(), "arm", **options)
                manifests = list(root.rglob("manifest.json"))
                if options.get("missing"):
                    manifest, = manifests
                    self.assertEqual([r["soc"] for r in json.loads(manifest.read_bytes())["results"]],
                                     ["ascend910b"])
                else:
                    self.assertFalse(manifests)


class RegressionTests(unittest.TestCase):
    def exercise(self, enabled, model_rc, atk_rc, *, channel="daily", branch="v26.12.0"):
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            version = branch[1:] if channel == "release" else wheels.version_for(branch, "20261214", SHA)
            meta = dict(channel=channel, branch=branch, run_models=enabled, sha=SHA,
                        version=version, date="20261214", target="A5")
            order = []

            def model(cmd, env):
                self.assertIn("2026-12-14", cmd)
                self.assertIn("a5", cmd)
                order.append("model")
                if model_rc is None:
                    raise OSError("launch failed")
                dest = Path(cmd[-1])
                dest.mkdir()
                (dest / "summary.json").write_text(json.dumps(dict(
                    cases={"example": model_rc == 0}, passed=model_rc == 0, expected=1,
                    head_sha=env["CI_ACCURACY_HEAD_SHA"], package_version=env["CI_MODEL_PACKAGE_VERSION"])))
                return SimpleNamespace(returncode=model_rc)

            def atk(*args):
                order.append("atk")
                return atk_rc

            with patch.object(smoke.subprocess, "run", side_effect=model), patch.object(smoke, "run", side_effect=atk):
                result = smoke.run_regressions(None, meta, reports, 1)
            self.assertEqual(order, (["model"] if enabled else []) + (["atk"] if atk_rc is not None else []))
            self.assertEqual(result, int(bool(atk_rc) or (enabled and model_rc != 0)))

    def test_daily_other_branches_only_run_models_and_preserve_failures(self):
        for branch in ("main", "v26.11.0"):
            for model_rc in (0, 1, None):
                self.exercise(True, model_rc, None, branch=branch)

    def test_release_ignores_daily_atk_limit(self):
        self.exercise(True, 0, 1, channel="release", branch="v26.11.0")

    def test_atk_runs_once_after_models_even_if_failed_or_missing(self):
        for model_rc in (0, 1, None):
            for atk_rc in (0, 1):
                self.exercise(True, model_rc, atk_rc)

    def test_atk_runs_once_without_models(self):
        for atk_rc in (0, 1):
            self.exercise(False, None, atk_rc)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.objects = {}
        self.published = Mock(spec=["listObjects", "close"])
        self.published.listObjects.return_value = SimpleNamespace(
            status=200, body=SimpleNamespace(contents=[], isTruncated=False))
        self.buckets = []
        self.removed = []
        self.puts = []
        self.package = wheels.SOC_TO_PACKAGE["ascend910b"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wheel = Path(tmp.name) / wheels.wheel_name(self.package, "main", "20261214", SHA, "aarch64")
        self.wheel.write_bytes(b"built bytes")
        self.info = dict(package=self.package, channel="daily", sha256=build_env.digest(self.wheel),
                         branch="main", build_id="42-1")
        env = patch.dict(os.environ, FLA_PKG_RUN_ROOT=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        headers = patch.dict(sys.modules, {"obs": SimpleNamespace(PutObjectHeader=SimpleNamespace)})
        headers.start()
        self.addCleanup(headers.stop)
        sleep = patch("upload_plan.time.sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def listObjects(self, bucket, prefix, **kwargs):
        contents = [SimpleNamespace(key=k, etag=v.etag, size=v.size)
                    for k, v in self.objects.items() if k.startswith(prefix)]
        return SimpleNamespace(status=200, body=SimpleNamespace(contents=contents, isTruncated=False))

    def putFile(self, bucket, key, path, headers, metadata=None):
        data = Path(path).read_bytes()
        md5 = hashlib.md5(data, usedforsecurity=False)
        self.assertEqual(base64.b64decode(headers.md5), md5.digest())
        self.assertEqual(headers.contentLength, len(data))
        self.puts.append(key)
        self.buckets.append(bucket)
        self.objects[key] = obs.RemoteObject(len(data), md5.hexdigest())
        return SimpleNamespace(status=200)

    def deleteObject(self, bucket, key):
        if "/latest/" in key:
            self.removed.append(key)
        del self.objects[key]
        return SimpleNamespace(status=204)

    def test_routes_credentials_and_closes_both_devcloud_clients(self):
        staging = Mock(wraps=self)
        staging.close = Mock()
        with patch.object(obs, "build_client", side_effect=[self.published, staging]) as client:
            upload_plan.upload(self.wheel, self.info, "staging-ak", "staging-sk", "staging",
                               packages=("packages-ak", "packages-sk"))
        self.assertEqual([c.args for c in client.call_args_list], [
            ("https://obs.cn-north-4.myhuaweicloud.com", "packages-ak", "packages-sk"),
            ("https://obs.cn-southwest-2.myhuaweicloud.com", "staging-ak", "staging-sk")])
        key = f"{upload_plan.STAGING_PREFIX}/{self.wheel.name}"
        self.assertEqual(self.published.listObjects.call_args.args, (obs.DEFAULT_BUCKET,))
        self.assertEqual(self.published.listObjects.call_args.kwargs["prefix"], key)
        self.assertEqual(self.buckets, [upload_plan.STAGING_BUCKET])
        self.published.close.assert_called_once()
        staging.close.assert_called_once()

    def test_missing_devcloud_credentials_never_use_mirror_as_fallback(self):
        with patch.object(obs, "build_client") as client:
            with self.assertRaisesRegex(RuntimeError, "Missing OBS credentials for staging"):
                upload_plan.upload(self.wheel, self.info, "", "", "staging", packages=("ak", "sk"))
            with self.assertRaisesRegex(RuntimeError, "Missing OBS credentials for packages"):
                upload_plan.upload(self.wheel, self.info, "ak", "sk", "staging", packages=("ak", ""))
            client.assert_not_called()

    def test_manual_packages_check_only_lists_the_devcloud_flat_directory(self):
        sdk = SimpleNamespace(ObsClient=Mock(), PutObjectHeader=SimpleNamespace)
        with patch.dict(sys.modules, {"obs": sdk}), patch.dict(os.environ, OBS_AK="ak", OBS_SK="sk"):
            import check_daily_archive
            sdk.ObsClient.return_value = self.published
            check_daily_archive.main("packages")
        self.assertEqual(self.published.listObjects.call_args.args, (obs.DEFAULT_BUCKET,))
        self.assertEqual(self.published.listObjects.call_args.kwargs["prefix"], upload_plan.STAGING_PREFIX + "/")
        self.published.listObjects.assert_called_once()

    def test_staging_probe_checks_obs_without_waiting_for_public_sync(self):
        sdk = SimpleNamespace(ObsClient=Mock(), PutObjectHeader=SimpleNamespace)
        client = Mock(wraps=self)

        def put(bucket, key, content, headers):
            self.assertEqual(bucket, upload_plan.STAGING_BUCKET)
            self.objects[key] = obs.RemoteObject(len(content), base64.b64decode(headers.md5).hex())
            return SimpleNamespace(status=200)

        with patch.dict(sys.modules, {"obs": sdk}), \
                patch.dict(os.environ, GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="1"), \
                patch("urllib.request.urlopen", side_effect=AssertionError("No public mirror polling")):
            import check_daily_archive
            with patch.object(check_daily_archive, "set_output") as output:
                client.putContent = Mock(side_effect=put)
                check_daily_archive.probe(client, cleanup=False)
                os.environ["PROBE"] = output.call_args.args[1]
                check_daily_archive.probe(client, cleanup=True)
                self.assertFalse(self.objects)
                client.putContent = Mock(return_value=SimpleNamespace(status=200))
                with self.assertRaisesRegex(RuntimeError, "Size or ETag mismatch"):
                    check_daily_archive.probe(client, cleanup=False)
        self.sleep.assert_not_called()

    def test_different_published_content_only_updates_staging_at_the_same_key(self):
        key = f"{upload_plan.STAGING_PREFIX}/{self.wheel.name}"
        entry = SimpleNamespace(key=key, etag="0" * 32, size=self.wheel.stat().st_size)
        self.published.listObjects.return_value.body.contents = [entry]
        upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
        self.assertEqual(self.puts, [key])
        self.assertEqual(self.buckets, [upload_plan.STAGING_BUCKET])
        self.assertFalse(self.removed)

    def test_published_identical_wheel_skips_staging_and_list_denied_prevents_write(self):
        key = f"{upload_plan.STAGING_PREFIX}/{self.wheel.name}"
        data = self.wheel.read_bytes()
        entry = SimpleNamespace(key=key, etag=hashlib.md5(data, usedforsecurity=False).hexdigest(), size=len(data))
        self.published.listObjects.return_value.body.contents = [entry]
        receipt = upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
        self.assertEqual(receipt["objects"], {key: "verified-published"})
        self.published.listObjects.return_value = SimpleNamespace(status=403)
        with self.assertRaisesRegex(RuntimeError, "403"):
            upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
        self.assertFalse(self.puts)

    def test_flat_staging_and_latest_have_separate_destinations(self):
        self.assertEqual(upload_plan.build_destinations("daily"), ("staging", "latest"))
        self.assertEqual(upload_plan.build_destinations("release"), ("release",))
        expected = set()
        for package in wheels.SOC_TO_PACKAGE.values():
            for arch in wheels.ARCH_TO_WHEEL.values():
                name = wheels.wheel_name(package, "main", "20261214", SHA, arch)
                file = self.wheel.with_name(name)
                file.write_bytes(self.wheel.read_bytes())
                info = dict(self.info, package=package)
                upload_plan.publish(self, file, info, "staging", packages_client=self.published)
                upload_plan.publish(self, file, info, "latest")
                expected.add(f"{obs.NIGHTLY_PREFIX}/flash-linear-attention-npu/{name}")
                expected.add(f"{obs.NIGHTLY_PREFIX}/{package.replace('_', '-')}/latest/{name}")
                with self.assertRaises(ValueError):
                    upload_plan.publish(self, file, info, "history")
        self.assertEqual(self.buckets, ["ascend-ci-artifacts-staging", obs.DEFAULT_BUCKET] * 6)
        self.assertEqual(set(self.objects), expected)

    def test_main_latest_replaces_only_the_same_branch_and_architecture(self):
        prefix = f"{obs.NIGHTLY_PREFIX}/flash-linear-attention-npu-a2/latest/"
        old = prefix + self.wheel.name.replace("20261214", "20261213")
        other_arch = old.replace("aarch64", "x86_64")
        version = prefix + wheels.wheel_name(self.package, "v26.12.0", "20261213", SHA, "aarch64")
        self.objects.update(dict.fromkeys([old, other_arch, version], obs.RemoteObject(3, "0" * 32)))
        upload_plan.publish(self, self.wheel, self.info, "latest")
        self.assertEqual(self.removed, [old])
        self.assertEqual(set(self.objects), {prefix + self.wheel.name, other_arch, version})

    def stage_daily(self, a2=True, a5=True):
        self.branch = "v26.12.0"
        self.plan = dict(daily(MONDAY), channel="daily", branches=[dict(branch=self.branch, sha=SHA)])
        self.folder = self.wheel.parent
        self.groups = {"A2": set(), "A5": set()}
        self.reports = {}
        for arch, platform, passed in (("arm", "A2", a2), ("x86", "A5", a5)):
            checked = []
            for row in wheels.expected_rows(self.plan):
                if row["arch"] != arch:
                    continue
                name = wheels.wheel_name(row["package"], self.branch, row["date"], SHA, row["wheel_arch"])
                slot = f"{row['soc']}-{arch}"
                wheel = self.folder / "out/daily" / self.branch / "wheels" / slot / name
                wheel.parent.mkdir(parents=True, exist_ok=True)
                wheel.write_bytes(name.encode())
                info = dict(row, wheel=name, channel="daily", build_id="42-1", sha256=build_env.digest(wheel))
                parent = f"{obs.NIGHTLY_PREFIX}/{row['package'].replace('_', '-')}"
                self.groups["A5" if row["soc"] == "ascend950" else "A2"].add(f"{parent}/{name}")
                key = f"{parent}/latest/{name}"
                self.objects[key.replace("20261214", "20261213")] = obs.RemoteObject(3, "0" * 32)
                upload_plan.publish(self, wheel, info, "latest")
                checked.append(info)
            report = self.folder / f"daily-42-1-{platform}" / self.branch / "upload.json"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps(dict(branch=self.branch, arch=arch, slot=platform, build_id="42-1",
                                              smoke_passed=passed, built=checked)))
            self.reports[platform] = report
        self.assertEqual(len(self.removed), 6)
        self.assertEqual(len(self.objects), 6)
        self.assertTrue(all("/latest/" in k for k in self.objects))
        self.assertEqual(set(self.buckets), {obs.DEFAULT_BUCKET})

    def finish(self):
        approved = finalize_daily.decide(self.plan, "42-1", self.folder)

        def local(root, plan, row, run):
            name = wheels.wheel_name(row["package"], self.branch, row["date"], SHA, row["wheel_arch"])
            wheel, = (root / "out").rglob(name)
            return wheel, dict(row, channel="daily", sha256=build_env.digest(wheel))

        def publish(wheel, info, ak, sk, dest):
            self.assertEqual((ak, sk, dest), ("ak", "sk", "history"))
            upload_plan.publish(self, wheel, info, dest)

        with patch.object(finalize_daily, "checked_wheel", side_effect=local), \
                patch.object(finalize_daily, "upload", side_effect=publish), \
                patch.dict(os.environ, OBS_ACCESS_KEY="ak", OBS_SECRET_KEY="sk"):
            return max(finalize_daily.finalize(self.plan, "42-1", arch, approved) for arch in wheels.TARGETS)

    def test_both_groups_pass_publish_six_parent_wheels(self):
        self.stage_daily()
        with patch("urllib.request.urlopen", side_effect=AssertionError("No public mirror polling")):
            self.assertEqual(self.finish(), 0)
        self.sleep.assert_not_called()
        self.assertEqual(set(self.puts[6:]), self.groups["A2"] | self.groups["A5"])
        self.assertEqual(len(self.objects), 12)

    def test_failed_a5_only_archives_a2_and_a3_and_keeps_all_latest(self):
        self.stage_daily(a5=False)
        before = self.objects.copy()
        self.assertEqual(self.finish(), 0)
        self.assertEqual(set(self.puts[6:]), self.groups["A2"])
        self.assertEqual(len(self.groups["A2"]), 4)
        self.assertTrue(before.items() <= self.objects.items())

    def test_failed_a2_only_archives_a5(self):
        self.stage_daily(a2=False)
        self.assertEqual(self.finish(), 0)
        self.assertEqual(set(self.puts[6:]), self.groups["A5"])

    def test_approved_history_upload_failure_still_fails_finalize(self):
        self.stage_daily(a2=False)
        # A successful PUT without a matching source object is not an upload receipt.
        for status in (403, 200):
            with self.subTest(status=status), \
                    patch.object(self, "putFile", return_value=SimpleNamespace(status=status)) as put:
                self.assertEqual(self.finish(), 1)
                self.assertEqual({call.args[1] for call in put.call_args_list}, self.groups["A5"])
        self.sleep.assert_not_called()

    def test_mismatched_attempt_or_missing_report_never_touches_latest(self):
        self.stage_daily()
        before = self.objects.copy()
        self.assertEqual(finalize_daily.decide(self.plan, "42-2", self.folder), {})
        self.reports["A5"].unlink()
        self.assertEqual(finalize_daily.decide(self.plan, "42-1", self.folder), {})
        self.assertEqual(self.objects, before)

    def test_incomplete_a3_or_mismatched_sha_blocks_whole_a2_group(self):
        self.stage_daily()
        path = self.reports["A5"]
        report = json.loads(path.read_text())
        a3 = next(r for r in report["built"] if r["soc"] == "ascend910_93")
        a3["sha"] = "b" * 40
        for remove in (False, True):
            if remove:
                report["built"].remove(a3)
            path.write_text(json.dumps(report))
            approved = finalize_daily.decide(self.plan, "42-1", self.folder)
            self.assertEqual(set(approved), {k.split("/")[-1] for k in self.groups["A5"]})

    def test_approved_hash_is_rechecked_before_history_upload(self):
        self.stage_daily()
        wheel = next((self.folder / "out").rglob("*.whl"))
        wheel.write_bytes(b"changed")
        self.assertEqual(self.finish(), 1)
        self.assertFalse(any(k.endswith(wheel.name) for k in self.puts[6:]))

    def test_same_name_replacement_survives_failed_smoke_without_a_local_backup(self):
        name = wheels.wheel_name(self.package, "v26.12.0", "20261214", SHA, "aarch64")
        key = f"{obs.NIGHTLY_PREFIX}/flash-linear-attention-npu-a2/latest/{name}"
        self.objects[key] = obs.RemoteObject(3, "0" * 32)
        self.stage_daily(a2=False, a5=False)
        before = self.objects.copy()
        self.assertEqual(finalize_daily.decide(self.plan, "42-1", self.folder), {})
        self.assertEqual(self.objects, before)
        self.assertEqual(self.objects[key].size, len(name.encode()))
        self.assertEqual(len(self.objects), 6)

    def test_no_atk_does_not_approve_history(self):
        for branch in ("main", "v26.11.0"):
            plan = dict(daily(MONDAY), channel="daily", branches=[dict(branch=branch, sha=SHA)])
            self.assertEqual(finalize_daily.decide(plan, "42-1", self.wheel.parent), {})

    def test_unverified_latest_never_removes_the_old_wheel(self):
        name = wheels.wheel_name(self.package, "v26.12.0", "20261214", SHA, "aarch64")
        wheel = self.wheel.with_name(name)
        wheel.write_bytes(b"new")
        info = dict(self.info, branch="v26.12.0", sha256=build_env.digest(wheel))
        old = obs.NIGHTLY_PREFIX + "/flash-linear-attention-npu-a2/latest/" + name.replace("20261214", "20261213")
        self.objects[old] = obs.RemoteObject(3, "0" * 32)
        with patch.object(self, "putFile", return_value=SimpleNamespace(status=200)), self.assertRaises(RuntimeError):
            upload_plan.publish(self, wheel, info, "latest")
        self.assertIn(old, self.objects)
        self.assertFalse(self.removed)

    def test_lost_response_reuses_verified_object_and_403_is_not_retried(self):
        original = self.putFile

        def committed(*args, **kwargs):
            original(*args, **kwargs)
            raise TimeoutError
        with patch.object(self, "putFile", side_effect=committed) as put:
            upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
            put.assert_called_once()
        self.objects.clear()
        with patch.object(self, "putFile", return_value=SimpleNamespace(status=403)), self.assertRaises(RuntimeError):
            upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
        self.sleep.assert_called_once_with(30)

    def test_daily_retransmits_same_file_and_key_with_bounded_retries(self):
        original = self.putFile
        calls = []

        def recover(*args, **kwargs):
            calls.append(args)
            if len(calls) < 4:
                raise TimeoutError
            return original(*args, **kwargs)

        with patch.object(self, "putFile", side_effect=recover):
            upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
        self.assertEqual(calls, [calls[0]] * 4)
        self.assertEqual(self.sleep.call_count, 3)
        self.objects.clear()
        with patch.object(self, "putFile", side_effect=TimeoutError) as put, self.assertRaises(RuntimeError):
            upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
        self.assertEqual(put.call_count, 4)

    def test_release_does_not_retry_daily_timeouts(self):
        with patch.object(self, "putFile", side_effect=TimeoutError) as put, self.assertRaises(RuntimeError):
            upload_plan.publish(self, self.wheel, dict(self.info, channel="release"), "release")
        put.assert_called_once()
        self.sleep.assert_not_called()

    def test_release_replaces_six_wheels_and_skips_identical_retries(self):
        expected = {}
        for commit in ("a", "b"):
            for package in wheels.SOC_TO_PACKAGE.values():
                for arch in wheels.ARCH_TO_WHEEL.values():
                    name = f"{package}-26.11.0-py3-none-manylinux_2_34_{arch}.whl"
                    wheel = self.wheel.with_name(name)
                    # Same length across builds: size alone cannot identify the content.
                    data = f"{name}:{commit}".encode()
                    wheel.write_bytes(data)
                    info = dict(package=package, channel="release", branch="v26.11.0", sha=commit * 40,
                                sha256=build_env.digest(wheel))
                    key = f"{obs.PREFIX_ROOT}/{package.replace('_', '-')}/{name}"
                    expected[key] = obs.RemoteObject(len(data), hashlib.md5(data, usedforsecurity=False).hexdigest())
                    self.assertEqual(upload_plan.publish(self, wheel, info, "release")["objects"], {key: "uploaded"})
                    retry = upload_plan.publish(self, wheel, info, "release")
                    self.assertEqual(retry["objects"], {key: "verified-existing"})
            self.assertEqual(self.objects, expected)
        self.assertEqual(len(self.puts), 12)
        self.assertFalse(self.removed)

    def test_release_fails_when_put_succeeds_but_previous_bytes_remain(self):
        wheel = self.wheel.with_name(f"{self.package}-26.11.0-py3-none-manylinux_2_34_aarch64.whl")
        wheel.write_bytes(b"old")
        info = dict(self.info, channel="release", sha256=build_env.digest(wheel))
        key, = upload_plan.publish(self, wheel, info, "release")["objects"]
        previous = self.objects[key]
        wheel.write_bytes(b"new")
        info["sha256"] = build_env.digest(wheel)
        with patch.object(self, "putFile", return_value=SimpleNamespace(status=200)) as put:
            with self.assertRaisesRegex(RuntimeError, "size/ETag verification failed"):
                upload_plan.publish(self, wheel, info, "release")
            put.assert_called_once()
        self.assertEqual(self.objects[key], previous)
        self.assertFalse(self.removed)

    def test_successful_put_with_wrong_etag_does_not_authorize_cleanup(self):
        with patch.object(self, "putFile", return_value=SimpleNamespace(status=200)), self.assertRaises(RuntimeError):
            upload_plan.publish(self, self.wheel, self.info, "staging", packages_client=self.published)
        self.assertFalse(self.removed)
