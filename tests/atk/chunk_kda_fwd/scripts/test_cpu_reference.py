"""CPU regressions for chunk_kda_fwd. Requires PyTorch but not ATK or an NPU."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
except (ImportError, OSError):
    torch = None


@unittest.skipIf(torch is None, "CPU PyTorch is unavailable")
class GateDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only stub ATK's import-time interfaces, not the reference calculations.
        stubs = {name: types.ModuleType(name) for name in (
            "atk.configs.dataset_config", "atk.configs.results_config",
            "atk.tasks.api_execute", "atk.tasks.api_execute.base_api",
        )}
        stubs["atk.configs.dataset_config"].InputDataset = object
        stubs["atk.configs.results_config"].TaskResult = object
        stubs["atk.tasks.api_execute"].register = lambda name: lambda cls: cls
        stubs["atk.tasks.api_execute.base_api"].BaseApi = object
        source = Path(__file__).resolve().parents[1] / "executor_chunk_kda_fwd.py"
        module_spec = importlib.util.spec_from_file_location("kda_fwd_under_test", source)
        cls.executor = importlib.util.module_from_spec(module_spec)
        stubs[module_spec.name] = cls.executor
        with patch.dict(sys.modules, stubs):
            module_spec.loader.exec_module(cls.executor)

    def setUp(self):
        self.spec = dict(
            B=1, H=1, HV=1, T=65, K=128, V=128, chunk_size=64, layout="BNSD",
            q_dtype="bf16", g_dtype="fp32", beta_dtype="bf16", seed=1559,
            data_scale=0.05, gate_scale=1.0, scale=128 ** -0.5, initial_state=True,
            safe_gate=True, lower_bound=-5.0, dt_bias=False, use_gate_in_kernel=False,
            output_final_state=True, disable_recompute=True, return_intermediate_states=False,
            state_v_first=False, explicit_chunk_indices=False,
        )
        self.inputs = self.executor._prepare_inputs(
            self.spec, torch.zeros(1, dtype=torch.bfloat16), torch.zeros(1), high_precision=True,
        )
        self.inputs.g.fill_(-0.5)
        self.executor._REFERENCE_CACHE.clear()

    def test_gate_units_and_chunk_reset(self):
        steps = torch.arange(65, dtype=torch.float64) % 64 + 1
        expected = (-0.5 * steps).view(1, 1, 65, 1).expand(1, 1, 65, 128)
        for reference in (self.executor._torch_fp64_golden, self.executor._reference_impl):
            with self.subTest(reference=reference.__name__):
                default = reference(self.inputs, self.spec)
                base2 = reference(self.inputs, dict(self.spec, use_exp2=True))
                natural = reference(self.inputs, dict(self.spec, use_exp2=False))
                torch.testing.assert_close(natural[2], expected, rtol=0, atol=0)
                torch.testing.assert_close(base2[2] * math.log(2.0), expected, rtol=0, atol=1e-12)
                for index in (0, 1, 2):
                    torch.testing.assert_close(default[index], base2[index], rtol=0, atol=0)
                for index in (0, 1):
                    torch.testing.assert_close(natural[index], base2[index], rtol=0, atol=0)

    def test_public_switch(self):
        kwargs = self.executor._public_kwargs
        self.assertIs(kwargs(self.inputs, self.spec)["use_exp2"], True)
        for value, expected in ((None, True), (True, True), (False, False), ("false", False)):
            with self.subTest(value=value):
                spec = dict(self.spec, use_exp2=value)
                self.assertIs(kwargs(self.inputs, spec)["use_exp2"], expected)

    def test_direct_launch_does_not_accept_natural_gate(self):
        spec = dict(self.spec, route="direct_launch", use_exp2=False)
        with self.assertRaisesRegex(ValueError, "use_exp2"):
            self.executor._run_positive_npu(self.inputs, spec)


if __name__ == "__main__":
    unittest.main()
