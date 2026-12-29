# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only semantic checks. No Stable wrapper, vendor libraries or ATK required."""

import importlib.util
import json
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

ATK = Path(__file__).resolve().parents[2] / "atk" / "flashgdn_fwd"
if torch is not None:
    with patch.object(sys, "path", [str(ATK / "scripts"), *sys.path]):
        from flashgdn_cases import CASES, PERF_CASES, Case, make_inputs, step2_views, tensor_specs
        from flashgdn_reference import SLOTS, flashgdn_cpu

        spec = importlib.util.spec_from_file_location("verify_flashgdn", ATK / "scripts" / "verify.py")
        verify = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verify)


@unittest.skipIf(torch is None, "CPU PyTorch required")
class FlashGdnReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_two_token_hand_solution(self):
        # Constant unit key, beta=1/2, decay=1/2, values 4 and 6. State at t=0 is 2;
        # at t=1 the decayed state is 1 and the update adds (6-1)/2.
        values = make_inputs(Case(2, scale=0.25, gate=True, sigmoid=True, save=True, states=True), 1)
        for x in values.values():
            if isinstance(x, torch.Tensor):
                x.zero_()
        values["q"][..., 0] = 1
        values["k"][..., 0] = 1
        values["v"][0, :, 0, 1] = torch.tensor([4, 6], dtype=torch.bfloat16)
        o, ht, gc, a, beta, h, q, k, qr, kr = flashgdn_cpu(**values)
        self.assertEqual(o[0, :, 0, 1].tolist(), [0.5, 0.875])
        self.assertEqual(ht[0, 0, 0, 1].item(), 3.5)
        self.assertEqual(h.count_nonzero(), 0)
        torch.testing.assert_close(gc.flatten(), -torch.tensor([2., 4.]).log())
        self.assertTrue(torch.all(beta == 0.5))
        self.assertEqual(a[0, 0, :, :2].tolist(), [[1., 0.], [-0.25, 1.]])
        self.assertEqual(a[..., 2:].count_nonzero(), 0)
        self.assertEqual(q.data_ptr(), values["q"].data_ptr())
        self.assertEqual(k.data_ptr(), values["k"].data_ptr())
        self.assertIsNone(qr)
        self.assertIsNone(kr)

    def test_norm_gate_and_group_mapping(self):
        case = Case(1, "BNSD", hk=2, hv=4, norm=True, sigmoid=True, negative=True, save=True,
                    gate=True, scale=1.0)
        values = make_inputs(case, 42)
        values["k"].zero_()
        values["q"].zero_()
        values["q"][0, 1, 0, :2] = torch.tensor([3, 4], dtype=torch.bfloat16)
        values["k"][..., 1] = 1
        values["v"].fill_(1)
        values["beta"].zero_()
        o, _, gc, _, beta, _, qhat, _, qr, kr = flashgdn_cpu(**values)
        self.assertEqual(qr.shape, (1, 2, 1))
        self.assertAlmostEqual(qr[0, 0, 0].item(), 1000.0)
        self.assertAlmostEqual(qr[0, 1, 0].item(), 0.2)
        self.assertAlmostEqual(kr[0, 0, 0].item(), (1 + 1e-6) ** -0.5)
        self.assertTrue(torch.all(beta == 1))
        self.assertTrue(torch.all(o[:, :, :2] == 0))
        self.assertTrue(torch.all(o[:, :, 2:] == qhat[0, 1, 0, 1]))
        expected_gate = -values["a_log"].exp() * torch.log1p((values["g"] + values["dt_bias"]).exp())
        torch.testing.assert_close(gc, expected_gate)

    def test_chunk_size_controls_prefix_inverse_and_chunk_entry_state(self):
        chunk = 32
        case = Case(chunk + 1, chunk=chunk, initial="fp32", states=True, save=True)
        values = make_inputs(case, 10)
        _, _, gc, a, _, h, *_ = flashgdn_cpu(**values)
        self.assertEqual(a.shape, (1, 1, chunk + 1, chunk))
        self.assertEqual(a[..., -1, :].count_nonzero(), 1)
        self.assertTrue(torch.equal(gc[:, -1], values["g"][:, -1]))
        self.assertEqual(h.shape, (1, 2, 1, 128, 128))
        self.assertTrue(torch.equal(h[:, 0], values["initial_state"].bfloat16()))
        for name in ("q", "k", "v", "g", "beta"):
            values[name] = values[name][:, :chunk]
        ht = flashgdn_cpu(**values)[1]
        self.assertTrue(torch.equal(h[:, 1], ht.bfloat16()))

    def test_packed_v_first_layout_and_empty_sequences(self):
        case = Case(35, "TND", cu=(0, 0, 2, 2, 35, 35), hk=2, hv=4,
                    initial="bf16", states=True, save=True)
        inputs = make_inputs(case, 9)
        expected = flashgdn_cpu(**inputs)
        self.assertEqual(expected[0].shape, (35, 4, 128))
        self.assertEqual(expected[1].dtype, torch.bfloat16)
        self.assertEqual(expected[5].shape, (1, 3, 4, 128, 128))
        self.assertEqual(expected[6].shape, (1, 35, 2, 128))
        self.assertTrue(torch.equal(expected[1][[0, 2, 4]], inputs["initial_state"][[0, 2, 4]]))
        self.assertTrue(torch.equal(expected[5][0, :2], inputs["initial_state"][[1, 3]]))
        inputs.update(replace(case, layout="NTD", v_first=True).kwargs())
        for key in ("q", "k", "v"):
            inputs[key] = inputs[key].transpose(0, 1).contiguous()
        inputs["initial_state"] = inputs["initial_state"].transpose(-1, -2).contiguous()
        for name, x, y in zip(SLOTS, flashgdn_cpu(**inputs), expected):
            if name in ("ht", "h"):
                x = x.transpose(-1, -2)
            if name in ("q_hat", "k_hat"):
                x = x.transpose(1, 2)
            self.assertTrue(verify.same_bytes(x, y), name)

    def test_batched_packed_matches_compact_and_checks_indices(self):
        values = make_inputs(CASES["packed_bnsd"], 1462)
        raw = {name: values[name] for name in ("q", "k", "v", "g", "beta", "cu_seqlens")}
        expected = flashgdn_cpu(**raw)
        self.assertEqual(expected[0].shape, (1, 64, 4, 128))
        self.assertIsNone(expected[1])
        self.assertEqual(expected[3].shape, (1, 4, 64, 32))
        compact = {k: v.squeeze(0) if torch.is_tensor(v) else v for k, v in raw.items()}
        actual = flashgdn_cpu(**compact, layout="NTD", chunk_indices=[1, 0, 2, 0, 2, 1])
        for i, (x, y) in enumerate(zip(actual, expected)):
            self.assertTrue(verify.same_bytes(x.unsqueeze(0) if i == 0 else x, y), SLOTS[i])
        for invalid in ([1, 0, 2, 0], [1, 0, 2, 1, 2, 0], [0, 0, 2, 0, 2, 1]):
            with self.assertRaisesRegex(ValueError, "chunk_indices"):
                flashgdn_cpu(**raw, chunk_indices=invalid)

    def test_default_and_extension_masks(self):
        for name, present in (("default", (0, 2, 3, 6, 7)), ("packed", (0, 1)), ("initial", (0, 1)),
                              ("packed_bnsd", (0, 2, 3, 6, 7)), ("states", (0, 1, 5)), ("recompute", (0, 1, 4)),
                              ("alias32", (0, 1, 2, 3, 6, 7)), ("full32", tuple(range(10))),
                              ("noht", (0,)), ("vk_noht", (0, 2, 3, 4, 5, 6, 7, 8, 9))):
            with self.subTest(name=name):
                outputs = flashgdn_cpu(**make_inputs(CASES[name], 5))
                self.assertEqual(len(outputs), 10)
                self.assertEqual(tuple(i for i, x in enumerate(outputs) if x is not None), present)

    def test_bias_free_gate_strides_and_suppressed_ht(self):
        values = make_inputs(CASES["g1_step2"], 1462)
        self.assertNotIn("dt_bias", values)
        reference = flashgdn_cpu(**dict(values, dt_bias=torch.zeros_like(values["a_log"]), output_final_state=True))
        inputs = step2_views(values)
        for name in ("q", "k", "v"):
            self.assertEqual(inputs[name].stride(-1), 2)
            self.assertTrue(torch.equal(inputs[name], values[name]))
        actual = flashgdn_cpu(**inputs)
        self.assertIsNone(actual[1])
        self.assertIsNotNone(reference[1])
        for i in (0, *range(2, 10)):
            self.assertTrue(verify.same_bytes(actual[i], reference[i]), SLOTS[i])
        self.assertEqual(actual[6].data_ptr(), inputs["q"].data_ptr())
        self.assertEqual(actual[7].stride(-1), 2)

    def test_invalid_extensions(self):
        for update in (dict(use_exp2=True), dict(allow_neg_eigval=True), dict(chunk_size=16),
                       dict(chunk_size=64), dict(chunk_size=128), dict(chunk_indices=[0, 0]),
                       dict(use_gate_in_kernel=True), dict(a_log=torch.zeros(1))):
            with self.subTest(update=update), self.assertRaises(ValueError):
                flashgdn_cpu(**{**make_inputs(CASES["default"], 1), **update})

    def test_diagnostic_rejects_single_errors_and_signed_zero_difference(self):
        case = CASES["full32"]
        for name, ref in zip(SLOTS, flashgdn_cpu(**make_inputs(case, 1462))):
            self.assertTrue(verify.compare(name, ref, ref, case)["ok"])
            self.assertFalse(verify.compare(name, torch.zeros_like(ref), ref, case)["ok"], name)
            bad = ref.clone()
            bad.flatten()[0] = float("nan")
            self.assertFalse(verify.compare(name, bad, ref, case)["ok"], name)
            if name == "A":
                bad = ref.clone()
                bad[0, 0, -1, -1] = 1e-6
                self.assertEqual(verify.compare(name, bad, ref, case)["mismatches"], 1)
        self.assertFalse(verify.same_bytes(torch.tensor([0.]), torch.tensor([-0.])))

    def test_diagnostic_detects_bad_second_call_and_broken_alias(self):
        case = CASES["alias32"]
        values = make_inputs(case, 1462)
        expected = flashgdn_cpu(**values)
        changed = list(expected)
        changed[3] = changed[3].clone()
        changed[3][0, 0, 0, -1] = -0.0
        changed[6] = changed[6].clone()
        with patch.object(torch, "npu", create=True):
            dut = Mock(side_effect=[expected, tuple(changed)])
            report = verify.verify(dut, values, expected, case, 2)
        self.assertFalse(report["ok"])
        self.assertEqual(report["slots"]["A"]["different_repeats"], [2])
        self.assertTrue(report["slots"]["q_hat"]["alias_missing"])

    def test_frozen_atk_cases_match_matrix(self):
        for suffix, size in (("", 66), ("_perf", 6), ("_mss", 15)):
            rows = json.loads((ATK / f"atk_flashgdn_fwd{suffix}.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), size)
            for i, row in enumerate(rows):
                self.assertEqual(row["id"], i)
                name = row["name"].split("_", 3)[-1]
                case = (PERF_CASES if suffix == "_perf" else CASES)[name]
                tensors = row["inputs"][:-1]
                self.assertEqual(json.loads(row["inputs"][-1]["range_values"]), json.loads(json.dumps(asdict(case))))
                self.assertEqual([(x["name"], tuple(x["shape"]), x["dtype"]) for x in tensors],
                                 [(key, shape, dtype) for key, shape, dtype, _ in tensor_specs(case)])
                if not suffix:
                    self.assertEqual(row["default_seed"], 1462 + i % 3)
                    self.assertEqual(name, list(CASES)[i // 3])


if __name__ == "__main__":
    unittest.main()
