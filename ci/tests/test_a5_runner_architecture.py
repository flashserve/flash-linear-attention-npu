"""Keep one A5 gate schedulable on either native Linux CPU architecture."""

import base64
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


class A5RunnerArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
        cls.job = workflow["jobs"]["ascend-npu"]
        cls.routing = workflow["jobs"]["route-runners"]
        probe = yaml.safe_load((ROOT / ".github/workflows/npu-runner-probe.yml").read_text(encoding="utf-8"))
        cls.probe = probe["jobs"]["probe"]
        cls.slots = cls.job["strategy"]["matrix"]["include"]
        cls.platforms = {slot["platform"]: slot for slot in cls.slots}

    def labels(self, platform):
        slot = self.platforms[platform]
        return {"self-hosted", "linux", "npu", slot["hardware_label"], slot["pool_label"]}

    def matches(self, platform, runner_labels):
        # GitHub requires every runs-on label; label matching ignores case.
        return self.labels(platform) <= {label.casefold() for label in runner_labels}

    def test_matrix_keeps_exactly_one_a2_and_one_a5_slot(self):
        self.assertEqual(len(self.slots), 2)
        self.assertEqual(set(self.platforms), {"a2", "a5"})
        self.assertEqual(self.job["runs-on"], ["self-hosted", "linux", "${{ matrix.hardware_label }}",
                         "${{ matrix.pool_label }}", "${{ needs.route-runners.outputs[matrix.platform] || 'npu' }}"])
        self.assertIn("route-runners", self.job["needs"])
        self.assertIn("fla-ci-preferred", self.probe["runs-on"])
        for variable in ("CI_NPU_LOCK_DIR", "CI_FULL_RESOURCE_RUNNER_IPS", "CI_IMAGE", "CI_REQUIRE_PRELOADED_IMAGE"):
            self.assertEqual(self.probe["steps"][-1]["env"][variable], self.job["env"][variable])
        for probe_slot in self.probe["strategy"]["matrix"]["include"]:
            for field in ("pool_label", "hardware_label", "image", "require_preloaded_image"):
                self.assertEqual(probe_slot[field], self.platforms[probe_slot["platform"]][field])

    def probe_jobs(self, a2, a5):
        health_step = self.probe["steps"][-1]["name"]
        return [{"name": "probe-" + platform, "status": "queued" if state == "queued" else "completed",
                 "conclusion": state, "steps": [{"name": health_step, "conclusion": state}]}
                for platform, state in (("a2", a2), ("a5", a5))]

    @unittest.skipUnless(os.name == "posix", "requires a Linux runner")
    def test_probe_prepares_the_build_scripts_in_an_empty_runner_workspace(self):
        self.assertFalse(any("uses" in step and step["uses"].startswith("actions/checkout@")
                             for step in self.probe["steps"]))
        prepare = next(step for step in self.probe["steps"] if step.get("id") == "prepare")
        scripts = {name: (ROOT / "ci" / (name + ".sh")).read_bytes() for name in ("detect_npu", "run_ci_container")}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "output"
            env = dict(os.environ, RUNNER_TEMP=temp, GITHUB_OUTPUT=str(output))
            for name, script in scripts.items():
                env[name.upper()] = base64.b64encode(script).decode("ascii")
            subprocess.run(["bash", "-c", prepare["run"]], cwd=temp, env=env, check=True)
            key, path = output.read_text().strip().split("=", 1)
            self.assertEqual(key, "dir")
            for name, script in scripts.items():
                self.assertEqual((Path(path) / "ci" / (name + ".sh")).read_bytes(), script)

    def run_route(self, responses):
        route = next(step for step in self.routing["steps"] if step.get("id") == "route")
        harness = """
            const results = {};
            const responses = JSON.parse(process.argv[1]);
            let calls = 0;
            async function listJobsForWorkflowRun() {
              const response = responses[Math.min(calls++, responses.length - 1)];
              if (typeof response === 'number') {
                throw Object.assign(new Error('HTTP ' + response), {status: response});
              }
              return {data: {jobs: response}};
            }
            const github = {rest: {actions: {listJobsForWorkflowRun}}};
            const context = {repo: {}};
            const core = {info() {}, warning() {}, setOutput(k,v) {results[k]=v}};
            let now = 0;
            Date.now = () => now;
            const setTimeout = (cb, ms) => {now += ms; if (now > 120000) throw Error('Unbounded poll'); cb()};
        """
        script = (harness + "(async () => {" + route["with"]["script"] +
                  "})().then(() => console.log(JSON.stringify({results, calls, elapsed: now})))")
        out = subprocess.check_output(["node", "-e", script, json.dumps(responses)], text=True, timeout=5)
        return json.loads(out)

    def test_route_uses_each_platform_probe_and_bounds_wait_for_busy_or_offline_hosts(self):
        for states, expected in [
            (("success", "success"), ("fla-ci-preferred", "fla-ci-preferred")),
            (("failure", "success"), ("fla-ci-standby", "fla-ci-preferred")),
            (("queued", "success"), ("npu", "fla-ci-preferred")),
            (("queued", "queued"), ("npu", "npu")),
            (("skipped", "cancelled"), ("npu", "npu")),
        ]:
            with self.subTest(states=states):
                run = self.run_route([self.probe_jobs(*states)])
                self.assertEqual(run["results"], dict(zip(("a2", "a5"), expected)))
                self.assertLessEqual(run["elapsed"], 60_000)

    def test_route_waits_for_newly_dispatched_jobs_after_404(self):
        for a2, expected in (("success", "fla-ci-preferred"), ("failure", "fla-ci-standby")):
            with self.subTest(a2=a2):
                run = self.run_route([404, [], self.probe_jobs("queued", "success"), self.probe_jobs(a2, "success")])
                self.assertEqual(run["results"], {"a2": expected, "a5": "fla-ci-preferred"})
                self.assertEqual(run["calls"], 4)
                self.assertEqual(run["elapsed"], 15_000)

    def test_route_keeps_known_results_when_404_persists_until_timeout(self):
        run = self.run_route([self.probe_jobs("queued", "success"), 404])
        self.assertEqual(run["results"], {"a2": "npu", "a5": "fla-ci-preferred"})
        self.assertGreater(run["calls"], 2)
        self.assertEqual(run["elapsed"], 60_000)

    def test_route_stops_immediately_on_permission_error(self):
        run = self.run_route([403])
        self.assertEqual(run, {"results": {"a2": "npu", "a5": "npu"}, "calls": 1, "elapsed": 0})

    def test_a5_schedules_on_native_x64_and_arm64_runners(self):
        common = {"self-hosted", "Linux", "npu", "ascend950", "flash-linear-attention-npu-a5"}
        for architecture in ("X64", "ARM64"):
            with self.subTest(architecture=architecture):
                self.assertTrue(self.matches("a5", common | {architecture}))

    def test_a5_rejects_a2_and_runners_missing_its_dedicated_labels(self):
        a2 = {"self-hosted", "Linux", "ARM64", "npu", "flash-linear-attention-npu"}
        self.assertFalse(self.matches("a5", a2))
        for architecture in ("X64", "ARM64"):
            a5 = {"self-hosted", "Linux", architecture, "npu", "ascend950", "flash-linear-attention-npu-a5"}
            for missing in ("ascend950", "flash-linear-attention-npu-a5"):
                with self.subTest(architecture=architecture, missing=missing):
                    self.assertFalse(self.matches("a5", a5 - {missing}))

    def test_a2_keeps_its_existing_arm64_runner_and_image_policy(self):
        self.assertEqual(self.labels("a2"), {
            "self-hosted", "linux", "arm64", "npu", "flash-linear-attention-npu",
        })
        self.assertEqual(self.platforms["a2"]["soc"], "ascend910b")
        self.assertEqual(self.platforms["a2"]["image"], "fla-npu-ci:9.1.0-910b")
        self.assertEqual(self.platforms["a2"]["dockerfile"], "ci/Dockerfile")
        self.assertEqual(self.platforms["a2"]["require_preloaded_image"], "false")

    def test_a5_keeps_its_required_preloaded_native_image_policy(self):
        self.assertEqual(self.platforms["a5"]["soc"], "ascend950")
        self.assertEqual(self.platforms["a5"]["image"], "fla-npu-ci:9.1.0-950")
        self.assertEqual(self.platforms["a5"]["dockerfile"], "ci/Dockerfile.ascend950")
        self.assertEqual(self.platforms["a5"]["require_preloaded_image"], "true")
        for variable, field in (("CI_IMAGE", "image"), ("CI_DOCKERFILE", "dockerfile"),
                                ("CI_REQUIRE_PRELOADED_IMAGE", "require_preloaded_image")):
            self.assertEqual(self.job["env"][variable], "${{ matrix." + field + " }}")


if __name__ == "__main__":
    unittest.main()
