# SPDX-License-Identifier: BSD-3-Clause
"""Reproduce the 52 GDN scenarios shared by issues #1482 and #1483.

    python test_issue_models.py                 # CPU-only checks
    python test_issue_models.py --list          # JSON manifest
    python test_issue_models.py --npu 5         # one row, installed wheel + OPP
    python test_issue_models.py --npu all       # opt in to all 52, including 128 layers

Each selected row makes one public operator call with all layers. Row 36 alone
needs about 21 GiB for input tensors. The CPU reference processes one request
at a time, regenerating layer inputs from their seeds.
"""
import argparse
import hashlib
import json
import unittest

import numpy as np

from reference import bf16, metrics, reference, unpack


QWEN = (
    ("Qwen3.6-35B-A3B（TP1）", 12, 5, 16, 32, 30),
    ("Qwen3.6-35B-A3B（TP4）", 12, 5, 4, 8, 30),
    ("Qwen3.8-27B（TP1）", 4, 9, 16, 48, 48),
    ("Qwen3.8-27B（TP2）", 4, 9, 8, 24, 48),
)
GENERAL = ((1, 8, 1, 1), (1, 16, 4, 12), (16, 8, 6, 6),
           (16, 16, 16, 128), (32, 8, 4, 12), (32, 16, 4, 8))
LAYERS = (1, 2, 4, 8, 16, 32, 64, 128)
PLAN = ("src", "dst", "n", "q", "r", "m")


def cases():
    rows = list(QWEN)
    rows.extend(("Recurrent Commit 典型 Case", *shape, layers)
                for shape in GENERAL for layers in LAYERS)
    for i, (name, b, s, hk, hv, layers) in enumerate(rows, 1):
        seed = 17745200 + i
        rng = np.random.default_rng(seed)
        accepted = rng.integers(1, s, size=b).tolist()
        boundary = [int(rng.integers(1, count + 1)) for count in accepted]
        src = list(range(1, b + 1))
        yield dict(case_id=f"ISSUE-{i:02d}", suite="issue_model", model=name, seed=seed,
                   B=b, S=s, T=b*s, HK=hk, HV=hv, K=128, V=128, L=layers, N=2*b+1,
                   C=8, W=s+2, format="ND", src=src, dst=src, q=list(range(b+1, 2*b+1)),
                   n=accepted, r=boundary, m=boundary, null_block_id=0, align_mode=True,
                   dist="model52", state_dtype="bfloat16", conv_dtype="bfloat16",
                   tasks=2*layers*b*hv)


def layer_inputs(case, layer):
    """FP32 correction and raw BF16 pages. Only the write-only slots use sentinels."""
    n, h, k, s, width = (case[x] for x in ("N", "HV", "HK", "S", "W"))
    first_boundary = case["B"] + 1
    rng = np.random.default_rng([case["seed"], layer, 52])

    def draw(shape, scale, offset):
        values = rng.random((n, *shape), dtype=np.float32)
        return values * np.float32(scale) + np.float32(offset)

    conv = bf16(draw((case["C"], width), 2, -1))
    conv[first_boundary:, :, :width-s+1] = 0x55aa
    state = np.full((n, h, 128, 128), 0x4bad, dtype=np.uint16)
    # Uniform BF16 bit patterns on both signs over magnitudes [2**-6, 1).
    bits = rng.integers(0, 1536, size=state[:first_boundary].shape, dtype=np.uint16)
    bits += (bits >= 768).astype(np.uint16) * np.uint16(32768-768)
    state[:first_boundary] = bits + np.uint16(0x3c80)
    correction = draw((h, s, 128), .5, -.25)
    key = bf16(draw((k, s, 128), .5, -.25))
    decay = bf16(draw((h, s), .25, .75))
    return conv, state, correction, key, decay


def check_layer(case, layer, pages, conv, state):
    """Requests have disjoint source/final and snapshot pairs. Remap one pair to blocks 1 and 2."""
    np.testing.assert_array_equal(conv[0], pages[0][0])
    np.testing.assert_array_equal(state[0], pages[1][0])
    for b, (src, dest, steps, snap, offset, prefix) in enumerate(zip(*(case[k] for k in PLAN))):
        slots = [0, src, snap]
        pair = [x[slots][None] for x in pages]
        plan = ([1], [1], [steps], [2], [offset], [prefix])
        windows, same = reference(pair, plan, 0, True)
        _, high = reference(pair, plan, 0, True, high=True)
        np.testing.assert_array_equal(conv[[dest, snap]], windows[0, 1:])
        ratios = metrics(unpack(state[[dest, snap]]), high[0, 1:], same[0, 1:], True)
        if not np.all(ratios <= [5, 1.5, 1.5, 2]):
            raise AssertionError((case["case_id"], layer, b, ratios))


def run_npu(case):
    import torch
    import torch_npu
    from fla_npu.ops.ascendc import gdn_recoverssm_commit_compact_fused as commit

    device = torch.device("npu", torch_npu.npu.current_device())
    groups = [[] for _ in range(5)]
    for layer in range(case["L"]):
        for group, raw in zip(groups, layer_inputs(case, layer)):
            if raw.dtype == np.uint16:
                tensor = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)
            else:
                tensor = torch.from_numpy(raw)
            group.append(tensor.to(device))
    vectors = [torch.tensor(case[k], dtype=torch.int32, device=device) for k in PLAN]
    versions = [x._version for group in groups[:2] for x in group]
    result = commit(*groups, *vectors, case["null_block_id"], case["align_mode"])
    if result is not None or [x._version for group in groups[:2] for x in group] != [v+1 for v in versions]:
        raise AssertionError("in-place return value or version mismatch")
    for layer in range(case["L"]):
        pages = layer_inputs(case, layer)
        outputs = [group[layer].cpu().view(torch.int16).numpy().view(np.uint16) for group in groups[:2]]
        check_layer(case, layer, pages, *outputs)
        for group, raw in zip(groups[2:], pages[2:]):
            actual = group[layer].cpu()
            values = actual.view(torch.int16).numpy().view(np.uint16) if raw.dtype == np.uint16 else actual.numpy()
            np.testing.assert_array_equal(values, raw)
    for tensor, name in zip(vectors, PLAN):
        np.testing.assert_array_equal(tensor.cpu().numpy(), case[name])


class ModelPlanTest(unittest.TestCase):
    def test_issue_matrix(self):
        rows = list(cases())
        self.assertEqual(len(rows), 52)
        self.assertEqual(len({(r["B"], r["S"], r["HK"], r["HV"], r["L"]) for r in rows}), 52)
        for case in rows:
            with self.subTest(case=case["case_id"]):
                self.assertEqual(case["T"], case["B"] * case["S"])
                self.assertEqual(case["HV"] % case["HK"], 0)
                self.assertEqual(case["src"], case["dst"])
                self.assertEqual(case["m"], case["r"])
                self.assertEqual(case["src"] + case["q"], list(range(1, case["N"])))
                self.assertTrue(all(len(case[k]) == case["B"] for k in PLAN))
                self.assertTrue(all(0 < r <= n < case["S"] for r, n in zip(case["r"], case["n"])))
        lengths = json.dumps([(c["n"], c["r"]) for c in rows], separators=(",", ":"))
        self.assertEqual(hashlib.sha256(lengths.encode()).hexdigest(),
                         "f3e7fd6406400f8e39299356300f2a596ff5a997d34445ef9f32526f139dce64")

    def test_reference_pairs(self):
        # Single, grouped-key and multi-request examples. Also prove corrupt outputs fail.
        for case in list(cases())[4:21:8]:
            with self.subTest(case=case["case_id"]):
                pages = layer_inputs(case, 0)
                plan = tuple(case[k] for k in PLAN)
                window, same = reference([x[None] for x in pages], plan, 0, True)
                state = bf16(same[0])
                check_layer(case, 0, pages, window[0], state)
                state[1, 0, 0, 0] = 0x42f0
                with self.assertRaises(AssertionError):
                    check_layer(case, 0, pages, window[0], state)
                window[0, case["q"][0], 0, 0] ^= 1
                with self.assertRaises(AssertionError):
                    check_layer(case, 0, pages, window[0], bf16(same[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--npu", choices=["all"] + [str(i) for i in range(1, 53)], metavar="ROW|all")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(list(cases()), indent=2))
    elif args.npu:
        for index, item in enumerate(cases(), 1):
            if args.npu in ("all", str(index)):
                print(item["case_id"], "running", flush=True)
                run_npu(item)
                print(item["case_id"], "PASS", flush=True)
    else:
        unittest.main(argv=[__file__])
