"""Regenerate GDN smoke cases and check both CPU paths with PyTorch and ATK."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from cpu_dispatch import load_reference

PREPARE = "chunk_gated_delta_rule_fwd_prepare"
SOLVE = "solve_tri"


def load(op):
    module, _ = load_reference(ROOT / "cases", dict(op=op, reference=f"executor_{op}.py"))
    return module


def dispatch(ref, spec, high):
    # Simulate an ATK dataset that omits the non_param case_spec field.
    case = SimpleNamespace(
        id=0, name="cpu_reference", outputs=None, api_type="fla_smoke", inputs=[], expected_error_msg=None,
        get_input_data_config=lambda name: SimpleNamespace(range_values=json.dumps(spec)),
    )
    task = SimpleNamespace(case_config=case, backend="cpu", name="cpu_golden", device_id=0,
                           is_benchmark_task=high, task_type=[], mssanitizer=False)
    return ref.FunctionApi(task)(SimpleNamespace(kwargs={}), with_output=True)


class DoubleBenchmarkTests(unittest.TestCase):
    def test_prepare_numeric_coverage(self):
        """Check the actual values produced by the frozen seeds, independently of ATK pass criteria."""
        ref = load(PREPARE)
        group, = json.loads((ROOT / "cases" / PREPARE / "arch35/cases.json").read_bytes())
        specs = {row["id"]: json.loads(next(x["range_values"] for x in row["inputs"] if x["name"] == "case_spec"))
                 for row in group["cases"]}
        for case_id, s in specs.items():
            with self.subTest(case=case_id):
                inputs = ref.build_inputs(s, torch.device("cpu"))
                g = inputs["g"]
                dtype = torch.bfloat16 if s.get("g_dtype") == "bf16" else torch.float32
                rng = torch.Generator().manual_seed(s["seed"] + 4)
                raw = torch.randn((s["B"], s["HV"], s["T"]), generator=rng, dtype=torch.float32) * 0.2
                gate = s["use_gate_in_kernel"]
                expected = raw if gate else -raw.abs()
                torch.testing.assert_close(g, expected.to(dtype), rtol=0, atol=0)
                self.assertEqual(inputs["a_log"] is not None, gate)
                self.assertEqual(inputs["dt_bias"] is not None, gate)
                self.assertTrue((g < 0).any())
                self.assertEqual(bool((g > 0).any()), gate)

        # Same packed shape with gate off/on. Ignore the diagonal, upper triangle and unused tail columns.
        for case_id, gate in ((1035, False), (1041, True)):
            with self.subTest(case=case_id):
                s = specs[case_id]
                self.assertEqual(s["use_gate_in_kernel"], gate)
                self.assertTrue(s["output_a"] and not s["use_qk_l2norm_in_kernel"])
                prefix, _, _, a = ref.run_cpu(s, high_precision=True)[-4:]
                self.assertTrue((prefix <= 0).all())
                chunk = s["chunk_size"]
                for seq in a.split(s["seqlens"], dim=2):
                    rows = torch.arange(seq.shape[2]) % chunk
                    valid = seq[..., rows[:, None] > torch.arange(chunk)].abs()
                    self.assertTrue(((valid > 0) & (valid <= 1e-5)).any())
                    self.assertTrue((valid >= 1e-2).any())

    def test_regenerate(self):
        for op, arch in ((PREPARE, "arch35"), (SOLVE, "arch35"), (SOLVE, "arch22")):
            with self.subTest(op=op, arch=arch), tempfile.TemporaryDirectory() as tmp:
                folder = ROOT / "cases" / op
                output = Path(tmp) / "cases.json"
                subprocess.run([sys.executable, str(folder / f"gen_{op}.py"), "--smoke-arch", arch,
                                "--output", str(output)], check=True)
                generated = output.read_text(encoding="utf8")
                self.assertTrue(generated == (folder / arch / "cases.json").read_text(encoding="utf8"))
                group, = json.loads(generated)
                self.assertTrue(group["require_fp64_golden"])
                self.assertEqual(group["count"], len(group["cases"]))
                for case in group["cases"]:
                    self.assertEqual(list(case["standard"]["acc"]), ["cv_fused_double_benchmark"])
                    spec = next(i for i in case["inputs"] if i["name"] == "case_spec")
                    self.assertEqual(case["default_seed"], json.loads(spec["range_values"])["seed"])

    def test_prepare_packed(self):
        ref = load(PREPARE)
        spec = dict(B=1, HK=1, HV=2, T=67, K=128, V=128, chunk_size=64, seqlens=[2, 65],
                    dtype="bf16", seed=20260817, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, use_exp2=False)
        low = dispatch(ref, spec, False)
        self.assertEqual([t.dtype for t in low], [torch.bfloat16] * 2 + [torch.float32] * 4 + [torch.bfloat16] * 3)
        golden = dispatch(ref, spec, True)
        self.assertTrue(all(x.dtype == torch.float64 and torch.isfinite(x).all() for x in golden))
        q, k, q_rstd, k_rstd, beta, g, w, u, a = golden
        inputs = ref.build_inputs(spec, torch.device("cpu"))
        for name, normalized, rstd in (("q", q, q_rstd), ("k", k, k_rstd)):
            raw = inputs[name].double()
            expected = (raw.square().sum(-1) + 1e-6).rsqrt()
            torch.testing.assert_close(rstd, expected, atol=1e-13, rtol=1e-13)
            torch.testing.assert_close(normalized, raw * expected.unsqueeze(-1), atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(beta, 2 * inputs["beta"].double().sigmoid(), atol=1e-13, rtol=1e-13)
        raw_g = inputs["g"].double() + inputs["dt_bias"].double()[None, :, None]
        gate = -inputs["a_log"].double().exp()[None, :, None] * torch.nn.functional.softplus(raw_g)
        for start, stop in ((0, 2), (2, 66), (66, 67)):
            torch.testing.assert_close(g[:, :, start:stop], gate[:, :, start:stop].cumsum(-1),
                                       atol=1e-13, rtol=1e-13)
            # The first row in each block has an identity inverse, even after a tail.
            self.assertTrue((a[:, :, start, 0] == 1).all())
            self.assertFalse(a[:, :, start, 1:].count_nonzero())
            weight = beta[:, :, start, None]
            torch.testing.assert_close(u[:, :, start], inputs["v"][:, :, start].double() * weight,
                                       atol=1e-13, rtol=1e-13)
            torch.testing.assert_close(w[:, :, start], k[:, :, start] * weight * g[:, :, start, None].exp(),
                                       atol=1e-13, rtol=1e-13)
        spec.update(output_a=False, use_qk_l2norm_in_kernel=False)
        result = dispatch(ref, spec, True)
        self.assertEqual(len(result), 6)
        self.assertTrue(all(t.dtype == torch.float64 for t in result))

    def test_solve_a2_empty_sequences(self):
        ref = load(SOLVE)
        spec = dict(soc="ascend910b", layout="tnd", B=1, H=1, T=17, chunk_size=16,
                    seed=20260817, dtype="bf16", seqlens=[0, 16, 0, 1, 0])
        inputs = ref.build_inputs(spec, torch.device("cpu"))
        self.assertEqual(inputs["cu_seqlens"], [0, 0, 16, 16, 17, 17])
        self.assertEqual(inputs["chunk_indices"], [1, 0, 3, 0])
        for high in (False, True):
            result, = dispatch(ref, spec, high)
            self.assertEqual(result.dtype, torch.float64 if high else torch.bfloat16)
            self.assertEqual(result[-1, 0, 0].item(), 1)
            self.assertFalse(result[-1, 0, 1:].count_nonzero())
        for invalid in (dict(soc="ascend950"), dict(seqlens=[-1, 18]),
                        dict(seqlens=[0, 16]), dict(T=0, seqlens=[0, 0])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ref.build_inputs({**spec, **invalid}, torch.device("cpu"))

    def test_solve_inverse_and_padding(self):
        ref = load(SOLVE)
        for layout in ("bsnd", "bnsd", "tnd", "ntd"):
            with self.subTest(layout=layout):
                packed = layout in ("tnd", "ntd")
                spec = dict(layout=layout, B=1, H=2, T=22, chunk_size=16, seed=20260817,
                            dtype="fp16" if packed else "bf16", seqlens=[3, 19] if packed else None)
                low, = dispatch(ref, spec, False)
                self.assertEqual(low.dtype, torch.float16 if packed else torch.bfloat16)
                gold, = dispatch(ref, spec, True)
                self.assertEqual(gold.dtype, torch.float64)
                x = ref.build_inputs(spec, torch.device("cpu"))["x"].double()
                if layout in ("bnsd", "ntd"):
                    x, gold = x.transpose(-3, -2), gold.transpose(-3, -2)
                if not packed:
                    x, gold = x[0], gold[0]
                blocks = ((0, 3), (3, 19), (19, 22)) if packed else ((0, 16), (16, 22))
                for start, end in blocks:
                    n = end - start
                    eye = torch.eye(n, dtype=torch.float64).expand(2, n, n)
                    block = x[start:end, :, :n].transpose(0, 1)
                    inverse = gold[start:end, :, :n].transpose(0, 1)
                    torch.testing.assert_close((eye + block) @ inverse, eye, atol=1e-12, rtol=1e-12)
                    self.assertFalse(gold[start:end, :, n:].count_nonzero())


if __name__ == "__main__":
    unittest.main()
