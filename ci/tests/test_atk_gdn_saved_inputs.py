"""Check the forward intermediates supplied to the GDN backward ATK executors."""

import importlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest


CASES = Path(__file__).resolve().parents[2] / "tests/atk/smoke/cases"


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("atk"),
                     "requires the ATK CPU test environment")
class GdnSavedInputTests(unittest.TestCase):
    def test_packed_backward_inputs_match_forward(self):
        import torch

        self.addCleanup(setattr, sys, "path", sys.path.copy())
        sys.path.insert(0, str(CASES))
        for op in ("chunk_gated_delta_rule_bwd", "chunk_gated_delta_rule_bwd_finalize"):
            with self.subTest(op=op):
                executor = importlib.import_module(f"{op}.executor_{op}")
                rows = json.loads((CASES / op / "arch35/cases.json").read_bytes())[0]["cases"]
                specs = (json.loads(next(v["range_values"] for v in row["inputs"] if v["name"] == "case_spec"))
                         for row in rows)
                spec = next(s for s in specs if s["cu_seqlens"] and s["HK"] < s["HV"])
                device = torch.device("cpu")
                raw = executor.build_inputs(dict(spec, use_qk_l2norm=False, use_beta_sigmoid=False), device)
                saved = executor.build_inputs(dict(spec, use_qk_l2norm=True, use_beta_sigmoid=True), device)
                for name in ("q", "k"):
                    x = raw[name].float()
                    rstd = (x.square().sum(dim=-1) + 1e-6).rsqrt()
                    self.assertIsNone(raw[name + "_rstd"])
                    self.assertTrue(torch.equal(saved[name + "_rstd"], rstd))
                    self.assertTrue(torch.equal(saved[name], (x * rstd.unsqueeze(-1)).to(raw[name].dtype)))
                self.assertIsNone(raw["beta_raw"])
                self.assertTrue(torch.equal(saved["beta"], saved["beta_raw"].float().sigmoid().to(saved["beta"].dtype)))
                if op == "chunk_gated_delta_rule_bwd":
                    self.check_saved_a(torch, spec, saved)

    def check_saved_a(self, torch, spec, saved):
        heads_per_key = spec["HV"] // spec["HK"]
        exp = torch.exp2 if spec["use_exp2"] else torch.exp
        for left, right in zip(spec["cu_seqlens"], spec["cu_seqlens"][1:]):
            for start in range(left, right, spec["chunk_size"]):
                stop = min(start + spec["chunk_size"], right)
                width = stop - start
                for head in range(spec["HV"]):
                    k = saved["k"][0, head // heads_per_key, start:stop].double()
                    g = saved["g"][0, head, start:stop].double()
                    beta = saved["beta"][0, head, start:stop].double()
                    lower = (beta[:, None] * (k @ k.T) * exp(g[:, None] - g[None, :])).tril(-1)
                    expected = torch.linalg.inv(torch.eye(width, dtype=k.dtype) + lower)
                    a = saved["A"][0, head, start:stop]
                    self.assertEqual(a.dtype, torch.bfloat16)
                    torch.testing.assert_close(a[:, :width].double(), expected, atol=1e-6, rtol=0.0041)
                    self.assertEqual(a[:, width:].count_nonzero().item(), 0)
