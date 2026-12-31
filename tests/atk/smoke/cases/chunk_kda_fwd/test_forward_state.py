"""CPU-only regression for the state used by the KDA V2 forward reference."""

import importlib.util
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
class ForwardStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Stub only ATK registration; run the real Prepare and forward references.
        stubs = {name: types.ModuleType(name) for name in (
            "atk.configs.dataset_config", "atk.configs.results_config",
            "atk.tasks.api_execute", "atk.tasks.api_execute.base_api",
        )}
        stubs["atk.configs.dataset_config"].InputDataset = object
        stubs["atk.configs.results_config"].TaskResult = object
        stubs["atk.tasks.api_execute"].register = lambda name: lambda cls: cls
        stubs["atk.tasks.api_execute.base_api"].BaseApi = object
        source = Path(__file__).with_name("executor_chunk_kda_fwd_v2.py")
        spec = importlib.util.spec_from_file_location("kda_v2_under_test", source)
        cls.reference = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, stubs), patch.object(sys, "path", list(sys.path)):
            sys.modules.pop("executor_chunk_kda_fwd", None)
            sys.modules.pop("executor_chunk_kda_fwd_prepare_arch22", None)
            spec.loader.exec_module(cls.reference)

    def test_current_chunk_does_not_feed_back_into_its_own_output(self):
        for tokens, use_exp2 in ((1, True), (65, False)):
            with self.subTest(tokens=tokens, use_exp2=use_exp2):
                spec = dict(
                    B=1, H=1, HV=1, T=tokens, K=128, V=128, layout="BNSD",
                    chunk_size=64, scale=128 ** -0.5, state_v_first=False,
                    safe_gate=True, use_gate_in_kernel=False, use_exp2=use_exp2,
                    output_final_state=True, disable_recompute=True,
                    return_intermediate_states=False,
                )
                q = torch.zeros(1, 1, tokens, 128, dtype=torch.float64)
                q[..., 0] = 1
                v = torch.zeros_like(q)
                v[..., 1] = 1
                if tokens > 1:
                    v[:, :, -1, 1] = 0.25
                inputs = types.SimpleNamespace(
                    q=q, k=q.clone(), v=v, g=torch.full_like(q, -0.5),
                    beta=torch.ones_like(q[..., 0]), A_log=None, dt_bias=None,
                    cu_seqlens=None, chunk_indices=None, initial_state=None,
                )
                out, state, *_ = self.reference.PublicForwardApi._run_fp64(inputs, spec)
                # q = k = e0 and beta = 1 overwrite the first row of the
                # recurrent state with v_t at each step, irrespective of decay.
                expected = v.transpose(1, 2) * spec["scale"]
                torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)
                torch.testing.assert_close(state[:, :, 0], v[:, :, -1], rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
