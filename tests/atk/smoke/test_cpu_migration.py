"""Small independent mathematical checks for the migrated CPU references.

Run with the same torch / ATK environment as smoke:
    python tests/atk/smoke/test_cpu_migration.py
"""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from atk.configs.case_config import CaseConfig


CASES = Path(__file__).resolve().parent / "cases"


def load(op, name):
    directory = CASES / op
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(op + "_test_reference", directory / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class CpuMigrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.solve = load("solve_tri", "executor_solve_tri.py")
        cls.prepare = load("chunk_gated_delta_rule_fwd_prepare", "executor_chunk_gated_delta_rule_fwd_prepare.py")
        cls.gdn = load("chunk_gated_delta_rule_fwd", "cpu_reference.py")
        cls.kda = load("chunk_kda_fwd_fused", "executor_smoke_chunk32.py")

    def test_non_param_case_spec_survives_atk_runtime_omission(self):
        for op, reference in (("solve_tri", self.solve),
                              ("chunk_gated_delta_rule_fwd_prepare", self.prepare)):
            group, = json.loads((CASES / op / "arch35/cases.json").read_text())
            for case in group["cases"]:
                config = CaseConfig(**case)
                expected = json.loads(config.get_input_data_config(name="case_spec").range_values)
                # non_param fields are absent after ATK input serialization.
                kwargs = {item["name"]: item["range_values"] for item in case["inputs"]
                          if item["type"] == "attr" and item["dtype"] != "non_param"}
                task = SimpleNamespace(case_config=config, backend="cpu", device_id=0,
                                       name="cpu_golden", is_benchmark_task=True,
                                       task_type=["accuracy"], disable_id_seed=False)
                api = reference.FunctionApi(task)
                with patch.object(reference, "run_cpu", return_value=(torch.ones(1),)) as run:
                    api(SimpleNamespace(kwargs=kwargs), True)
                actual = run.call_args.args[0]
                for key, value in expected.items():
                    self.assertEqual(actual.get(key), value, (op, case["id"], key))

    def test_solve_inverse_residual_and_input_identity(self):
        for layout in ("bsnd", "bnsd", "tnd", "ntd"):
            for dtype in ("fp16", "bf16"):
                with self.subTest(layout=layout, dtype=dtype):
                    spec = dict(B=1, H=2, T=7, chunk_size=4, seed=199, dtype=dtype, layout=layout)
                    if layout in ("tnd", "ntd"):
                        spec["seqlens"] = [2, 5]
                    native = self.solve.build_inputs(spec, torch.device("cpu"))
                    promoted = self.solve.build_inputs(spec, torch.device("cpu"), True)
                    torch.testing.assert_close(native["x"].float(), promoted["x"], rtol=0, atol=0)
                    high = self.solve.run_cpu(spec, True)
                    low = self.solve.run_cpu(spec, False)
                    self.assertEqual(high.dtype, torch.float64)
                    self.assertEqual(low.dtype, native["x"].dtype)
                    x, canon = self.solve._to_canonical_x(native["x"].double(), layout)
                    result, _ = self.solve._to_canonical_x(high, layout)
                    if canon == "bsnd":
                        x, result = x[0], result[0]
                    bounds = native["cu_seqlens"] or [0, 7]
                    for begin, end in zip(bounds, bounds[1:]):
                        for start in range(begin, end, 4):
                            size = min(4, end - start)
                            eye = torch.eye(size, dtype=torch.float64)
                            for head in range(2):
                                block = x[start:start + size, head, :size]
                                inv = result[start:start + size, head, :size]
                                torch.testing.assert_close((eye + block) @ inv, eye, rtol=1e-12, atol=1e-12)
                            self.assertEqual(result[start:start + size, :, size:].count_nonzero().item(), 0)

    def test_prepare_promotes_identical_quantized_inputs(self):
        for normalize in (False, True):
            for gate in (False, True):
                spec = dict(B=1, HK=1, HV=2, T=5, K=4, V=3, chunk_size=4,
                            dtype="bf16", seed=271, use_qk_l2norm_in_kernel=normalize,
                            use_gate_in_kernel=gate, use_beta_sigmoid_in_kernel=True,
                            seqlens=[2, 3])
                captured = []
                original = self.prepare._forward_ref
                def capture(inputs):
                    captured.append(inputs)
                    return original(inputs)
                with patch.object(self.prepare, "_forward_ref", side_effect=capture):
                    low = self.prepare.run_cpu(spec, False)
                    high = self.prepare.run_cpu(spec, True)
                for name, value in captured[0].items():
                    if torch.is_tensor(value) and value.is_floating_point():
                        torch.testing.assert_close(value.double(), captured[1][name], rtol=0, atol=0)
                self.assertEqual([x is None for x in low], [x is None for x in high])
                for index in (0, 1, 6, 7, 8):
                    self.assertEqual(low[index].dtype, torch.bfloat16)
                self.assertEqual(low[4].dtype, torch.float32)
                for value in high:
                    if value is not None:
                        self.assertEqual(value.dtype, torch.float64)
                        self.assertTrue(torch.isfinite(value).all())

    def test_prepare_one_token_formula(self):
        spec = dict(B=1, HK=1, HV=1, T=1, K=4, V=3, chunk_size=4,
                    dtype="bf16", seed=17, use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True,
                    use_exp2=False)
        inputs = self.prepare.build_inputs(spec, torch.device("cpu"))
        q, k, qr, kr, beta, g, w, u, a = self.prepare.run_cpu(spec, True)
        q0, k0 = inputs["q"].double(), inputs["k"].double()
        q_expected = q0 / (q0.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k_expected = k0 / (k0.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        beta_expected = inputs["beta"].double().sigmoid()
        torch.testing.assert_close(q, q_expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(k, k_expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(u, inputs["v"].double() * beta_expected.unsqueeze(-1), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(w, k_expected * (beta_expected * inputs["g"].double().exp()).unsqueeze(-1), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(a[..., 0], torch.ones_like(a[..., 0]), rtol=0, atol=0)
        self.assertEqual(a[..., 1:].count_nonzero().item(), 0)

    def test_prepare_fp32_accumulation_and_bf16_stage_boundaries(self):
        cpu = sys.modules[self.prepare.cpu_gdn_fwd_l2norm_to_recompute.__module__]
        x = torch.tensor([1e8, 1., -1e8]).reshape(1, 3, 1)
        self.assertEqual(cpu.cpu_chunk_local_cumsum(x, 4, scale=1)[0, 2, 0].item(), 0.)
        self.assertEqual(cpu.cpu_chunk_local_cumsum(x.double(), 4, scale=1)[0, 2, 0].item(), 1.)
        k = torch.tensor([.12, .23, -.34, .45], dtype=torch.bfloat16).reshape(1, 2, 1, 2)
        v = torch.tensor([-.31, .41], dtype=torch.bfloat16).reshape(1, 2, 1, 1)
        beta = torch.tensor([.37, .61]).reshape(1, 2, 1)
        g = torch.tensor([-.17, -.29]).reshape(1, 2, 1)
        a = cpu.cpu_chunk_kkt_solve(k, g, beta, 2, use_exp2=False)
        dot = (k[0, 1, 0].float() * k[0, 0, 0].float()).sum()
        off_diagonal = (-beta[0, 1, 0] * (g[0, 1, 0] - g[0, 0, 0]).exp() * dot).bfloat16()
        self.assertEqual(a.dtype, torch.bfloat16)
        self.assertEqual(a[0, 1, 0, 0], off_diagonal)
        w, u = cpu.cpu_recompute_w_u(k, v, beta, a, g, use_exp2=False)
        vb = (v.float() * beta.unsqueeze(-1)).bfloat16().float()
        kbg = (k.float() * beta.unsqueeze(-1) * g.exp().unsqueeze(-1)).bfloat16().float()
        for output, operand in ((w, kbg), (u, vb)):
            torch.testing.assert_close(output[:, 0], operand[:, 0], rtol=0, atol=0)
            expected = off_diagonal.float() * operand[:, 0] + operand[:, 1]
            torch.testing.assert_close(output[:, 1], expected, rtol=0, atol=0)

    def test_gdn_one_token_state_and_output(self):
        ref = self.gdn
        case = ref.GdnCase(1, 1, 1, 1, 128, 128, 64, 0.125, "state_zero_final")
        q = torch.full((1, 1, 1, 128), 0.125, dtype=torch.bfloat16)
        k = torch.full_like(q, 0.25)
        v = torch.full_like(q, 0.5)
        g = torch.full((1, 1, 1), -0.25)
        beta = torch.full((1, 1, 1), 0.5, dtype=torch.bfloat16)
        output, state, cumsum, a = ref.run_golden_reference(q, k, v, g, beta, case, q.dtype, True)
        expected_state = torch.full_like(state, 0.0625)
        torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
        torch.testing.assert_close(output, torch.full_like(output, 0.125), rtol=0, atol=0)
        torch.testing.assert_close(cumsum, g.double(), rtol=0, atol=0)
        self.assertEqual(a[..., 0].item(), 1)
        self.assertEqual(a[..., 1:].count_nonzero().item(), 0)
        for value in (output, state, cumsum, a):
            self.assertEqual(value.dtype, torch.float64)

    def test_kda_wrapper_retains_fp64_formula(self):
        upstream = self.kda.upstream
        values = dict(q=torch.full((1, 1, 1, 16), 0.125, dtype=torch.bfloat16),
                      k=torch.full((1, 1, 1, 16), 0.25, dtype=torch.bfloat16),
                      v=torch.full((1, 1, 1, 16), 0.5, dtype=torch.bfloat16),
                      g=torch.zeros((1, 1, 1, 16)), beta=torch.zeros((1, 1, 1)),
                      layout="BSND", scale=0.25, chunk_size=32, output_final_state=True)
        spec, cu, indices = upstream._derive_spec(values, "bf16", "fp32", "fp32", 0)
        api = self.kda.ChunkKdaFwdApi.__new__(self.kda.ChunkKdaFwdApi)
        api.high_precision = True
        api.spec = spec
        api.inputs = upstream._direct_inputs(values, spec, cu, indices, True)
        outputs = api(None)
        self.assertEqual(len(outputs), 2)
        for value in outputs:
            self.assertEqual(value.dtype, torch.float64)
        q = values["q"].double()
        k = values["k"].double()
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        state = k[0, 0, 0, :, None] * 0.25
        state = state.expand(16, 16)
        torch.testing.assert_close(outputs[1][0, 0], state, rtol=1e-12, atol=1e-12)
        expected = (q[0, 0, 0] @ state) * 0.25
        torch.testing.assert_close(outputs[0][0, 0, 0], expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
