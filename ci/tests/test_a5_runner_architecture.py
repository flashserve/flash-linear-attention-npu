"""Keep one A5 gate schedulable on either native Linux CPU architecture."""

import json
import subprocess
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
        self.assertEqual(self.probe["steps"][-1]["env"]["CI_NPU_LOCK_DIR"], self.job["env"]["CI_NPU_LOCK_DIR"])
        for probe_slot in self.probe["strategy"]["matrix"]["include"]:
            for field in ("pool_label", "hardware_label"):
                self.assertEqual(probe_slot[field], self.platforms[probe_slot["platform"]][field])

    def test_route_uses_each_platform_probe_and_bounds_wait_for_busy_or_offline_hosts(self):
        route = next(step for step in self.routing["steps"] if step.get("id") == "route")
        harness = """
            const results = {};
            const jobs = JSON.parse(process.argv[1]);
            const github = {rest:{actions:{listJobsForWorkflowRun: async () => ({data:{jobs}})}}};
            const context = {repo: {}};
            const core = {info() {}, warning() {}, setOutput(k,v) {results[k]=v}};
            let now = 0;
            Date.now = () => now;
            const setTimeout = (cb, ms) => {now += ms; if (now > 120000) throw Error('Unbounded poll'); cb()};
        """
        for states, expected in [
            (("success", "success"), ("fla-ci-preferred", "fla-ci-preferred")),
            (("failure", "success"), ("fla-ci-standby", "fla-ci-preferred")),
            (("queued", "success"), ("npu", "fla-ci-preferred")),
            (("queued", "queued"), ("npu", "npu")),
            (("skipped", "cancelled"), ("npu", "npu")),
        ]:
            jobs = [{"name": "probe-" + p, "status": "queued" if s == "queued" else "completed",
                     "conclusion": s, "steps": [{"name": self.probe["steps"][-1]["name"], "conclusion": s}]}
                    for p, s in zip(("a2", "a5"), states)]
            script = (harness + "(async () => {" + route["with"]["script"] +
                      "})().then(() => {if(now > 60000) process.exit(1); console.log(JSON.stringify(results))})")
            with self.subTest(states=states):
                out = subprocess.check_output(["node", "-e", script, json.dumps(jobs)], text=True, timeout=5)
                self.assertEqual(json.loads(out), dict(zip(("a2", "a5"), expected)))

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
