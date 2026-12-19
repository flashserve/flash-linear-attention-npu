"""Bootstrap the smoke framework with an empty registry, then enroll an operator."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


CI = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = load("smoke_catalog_runner", CI.parent / "tests/atk/smoke/run.py")
with patch.object(sys, "path", [str(CI / "model_cases"), *sys.path]):
    models = load("smoke_model_runner", CI / "model_cases/run.py")


class SmokeCatalogTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args):
        out = StringIO()
        with patch.object(smoke, "ROOT", self.root), patch.object(sys, "argv", ["run.py", *args]), redirect_stdout(out):
            smoke.main()
        return out.getvalue().strip()

    def test_empty_registry_and_first_operator(self):
        self.assertEqual(json.loads(self.cli("matrix")), {"include": []})
        self.assertEqual(self.cli("validate"), "0 cases in 0 groups across 0 platform suites")
        op = self.root / "cases/probe"
        (op / "arch35").mkdir(parents=True)
        catalog = op / "arch35/cases.json"
        case = {"id": 1, "name": "probe", "api_type": "fla_smoke", "standard": {"acc": smoke.STANDARD}}
        catalog.write_text(json.dumps([{"group": "smoke", "count": 1, "reference": "executor_probe.py", "cases": [case]}]))
        with self.assertRaisesRegex(ValueError, "one cases.json"):
            self.cli("validate")
        suite = {"source_root": "fla/ops/ascendc/probe", "platforms": {"arch35": True}}
        (op / "suite.json").write_text(json.dumps(suite))
        with self.assertRaisesRegex(ValueError, "missing reference"):
            self.cli("validate")
        (op / "executor_probe.py").touch()
        self.assertEqual(json.loads(self.cli("matrix")), {"include": [{"op": "probe", "platform": "arch35"}]})
        self.assertEqual(self.cli("validate"), "1 cases in 1 groups across 1 platform suites")
        catalog.parent.rename(op / "A5")
        suite["platforms"]["A5"] = True
        (op / "suite.json").write_text(json.dumps(suite))
        with self.assertRaisesRegex(ValueError, "Invalid platform"):
            self.cli("validate")
        del suite["platforms"]["arch35"]
        (op / "suite.json").write_text(json.dumps(suite))
        self.assertEqual(self.cli("validate"), "1 cases in 1 groups across 1 platform suites")

    def test_cli_rejects_product_names_for_both_commands(self):
        for command in (("affected", "--git-range", "HEAD^", "HEAD"), ("run", "--op", "probe")):
            for platform in ("A2", "A5"):
                with self.subTest(command=command[0], platform=platform), redirect_stderr(StringIO()) as err:
                    with self.assertRaises(SystemExit) as exit_status:
                        self.cli(*command, "--platform", platform)
                    self.assertEqual(exit_status.exception.code, 2)
                    self.assertIn("invalid choice", err.getvalue())

    def test_failed_group_finishes_the_operator_before_reporting_failure(self):
        groups = [({"op": "probe", "group": name}, [{"id": 1, "name": "case"}])
                  for name in ("first", "second", "third")]
        with patch.object(smoke, "run_suite", side_effect=[ValueError("bad report"), None, OSError("missing")]) as run:
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as result:
                smoke.run_operator(groups, self.root, 0)
        self.assertEqual([call.args[0]["group"] for call in run.call_args_list], ["first", "second", "third"])
        self.assertIn("probe failed groups: first, third", str(result.exception))
        self.assertIn("bad report", errors.getvalue())
        self.assertIn("missing", errors.getvalue())

    def test_empty_and_partial_model_catalogs(self):
        with patch.object(models, "HERE", self.root):
            self.assertEqual(models.plan(date(2026, 11, 28)), [])
            (self.root / "gdn_cases.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                models.plan(date(2026, 11, 28))

    def test_kda_bounds_and_tensor_seeds_are_stable_across_days(self):
        fixed = {"glm-flash": -5.0, "case1": -2.5, "bailing-v3-h2": -0.01}
        ids = list(fixed) + [f"model-{i}" for i in range(36)]
        cases = [{"id": ident} for ident in ids]
        catalog = dict(cases=cases, head_dim=128, cu_seqlens={})
        first = models.daily_plan(catalog, date(2026, 11, 30))
        later = models.daily_plan(dict(catalog, cases=cases[::-1]), date(2027, 1, 1))
        self.assertNotEqual(first["date"], later["date"])
        self.assertEqual(first["sampling_seed"], 20261118)
        self.assertEqual(first["sampling_seed"], later["sampling_seed"])
        self.assertEqual(first["cases"], later["cases"][::-1])
        bounds = {c["id"]: c["lower_bound"] for c in first["cases"]}
        self.assertEqual({ident: bounds.pop(ident) for ident in fixed}, fixed)
        for low, high in ((-5.0, -3.01), (-3.0, -1.01), (-1.0, -0.01)):
            self.assertEqual(len({b for b in bounds.values() if low <= b <= high}), 12)
