"""Check the candidate golden against token recurrence and unmodified FLA naive.

This runs on CPU only. It does not validate FLA Triton kernels or an NPU DUT.
Use --fla-naive with the fixed-version file; its SHA is recorded in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch

from cpu_reference import chunk_reference, recurrent_reference

FLA_COMMIT = "b0de6fc886300ef99b019591cd67abca3f77527b"
FLA_NAIVE_SHA256 = "6a65805401eb300df85b6297611a0dd158dd183423cf2bcd5e0f0ecdde3e9e7a"


def load_reference(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FLA_NAIVE_SHA256:
        raise ValueError("FLA naive.py does not match the pinned source SHA256")
    spec = importlib.util.spec_from_file_location("fixed_fla_gdn2_naive", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.naive_recurrent_gdn2, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fla-naive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gate-dtype-matrix", action="store_true",
                        help="Exercise all independent BF16/FP32 g/b/w dtype combinations")
    args = parser.parse_args()
    upstream, sha = load_reference(args.fla_naive)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(20261117)
    max_algebra, max_upstream = [0.0, 0.0], [0.0, 0.0]
    count = 0
    for D in (64, 128):
        for dtype in (torch.bfloat16, torch.float16):
            for length in (1, 64, 65):
                for varlen in (False, True):
                    for layout in ("BSND", "BNSD", "TND", "NTD"):
                        for gate_types in (range(8) if args.gate_dtype_matrix else (None,)):
                            B = 2 if not varlen and layout in {"BSND", "BNSD"} else 1
                            H = 2
                            q, k = (torch.randn(B, length, H, D, generator=gen).to(dtype)
                                    for _ in range(2))
                            q, k = (torch.nn.functional.normalize(t.float(), dim=-1).to(dtype)
                                    for t in (q, k))
                            v = (torch.randn(B, length, H, D, generator=gen) * .2).to(dtype)
                            g = -torch.rand(B, length, H, D, generator=gen) * .1 - .01
                            b = torch.rand(B, length, H, D, generator=gen)
                            write = torch.rand(B, length, H, D, generator=gen)
                            b = b.to(torch.bfloat16 if count % 2 else torch.float32)
                            write = write.to(torch.bfloat16 if count % 4 < 2 else torch.float32)
                            if gate_types is not None:
                                g = g.to(torch.bfloat16 if gate_types & 4 else torch.float32)
                                b = b.to(torch.bfloat16 if gate_types & 1 else torch.float32)
                                write = write.to(torch.bfloat16 if gate_types & 2 else torch.float32)
                            cu = [0, 0, length] if varlen and length == 1 else (
                                [0, 1, length] if varlen else None)
                            nseq = B if cu is None else len(cu) - 1
                            initial = torch.randn(nseq, H, D, D, generator=gen) * .01
                            v_first = bool(count % 2)
                            supplied_state = initial.transpose(-1, -2) if v_first else initial
                            before = supplied_state.clone()
                            mode = (length + D + int(varlen)) % 3
                            opts = dict(layout=layout, cu_seqlens=cu,
                                        initial_state=supplied_state, state_v_first=v_first,
                                        use_qk_l2norm_in_kernel=(D == 64))
                            expected_gate = g.double()
                            if mode:
                                a = torch.linspace(-2, -1, H)
                                bias = torch.linspace(-.1, .1, H * D)
                                opts.update(use_gate_in_kernel=True, safe_gate=(mode == 2),
                                            A_log=a, dt_bias=bias)
                                raw = g.double() + bias.double().reshape(H, D)
                                eig = a.double().exp().reshape(H, 1)
                                expected_gate = (-5 * torch.sigmoid(eig * raw) if mode == 2
                                                 else -eig * torch.nn.functional.softplus(raw))

                            def physical(t):
                                if layout == "BNSD":
                                    return t.transpose(1, 2)
                                if layout == "TND":
                                    return t.squeeze(0)
                                if layout == "NTD":
                                    return t.squeeze(0).transpose(0, 1)
                                return t

                            gates = tuple(t.squeeze(0) if cu is not None else t
                                          for t in (g, b, write))
                            inputs = (physical(q), physical(k), physical(v), *gates)
                            chunk = chunk_reference(*inputs, **opts)
                            direct = recurrent_reference(*inputs, **opts)
                            for i in (0, 1):
                                torch.testing.assert_close(chunk[i], direct[i], rtol=1e-10, atol=1e-11)
                                max_algebra[i] = max(max_algebra[i], (chunk[i] - direct[i]).abs().max().item())
                            torch.testing.assert_close(before, supplied_state, rtol=0, atol=0)
                            Q, Key = q.double(), k.double()
                            if opts["use_qk_l2norm_in_kernel"]:
                                Q = Q / (Q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
                                Key = Key / (Key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
                            spans = [(batch, 0, length) for batch in range(B)] if cu is None else [
                                (0, start, end) for start, end in zip(cu, cu[1:])]
                            expected_o = torch.empty_like(v, dtype=torch.float32)
                            expected_state = initial.clone()
                            for seq, (batch, start, end) in enumerate(spans):
                                if start == end:
                                    continue
                                data = [t[batch:batch+1, start:end] for t in
                                        (Q, Key, v, expected_gate, b, write)]
                                o, state = upstream(*data, initial_state=initial[seq:seq+1],
                                                    output_final_state=True)
                                expected_o[batch:batch+1, start:end] = o
                                expected_state[seq] = state[0]
                            if layout in {"TND", "NTD"}:
                                expected_o = expected_o.squeeze(0)
                            if v_first:
                                expected_state = expected_state.transpose(-1, -2)
                            for i, wanted in enumerate((expected_o, expected_state)):
                                torch.testing.assert_close(chunk[i], wanted.double(), rtol=2e-4, atol=2e-6)
                                max_upstream[i] = max(max_upstream[i], (chunk[i] - wanted).abs().max().item())
                            count += 1

    # The two gates must have their own roles; check an exact one-channel case.
    one = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    o, state = recurrent_reference(one, one, one * 3, one * 0, one * .5, one * .25,
                                   initial_state=one * 2, scale=1)
    torch.testing.assert_close(o, one * 1.75, rtol=0, atol=0)
    torch.testing.assert_close(state, one * 1.75, rtol=0, atol=0)
    # An integer layout code or cu cannot silently override an invalid gate rank.
    rejected = 0
    for override in ({"layout": "INVALID"}, {"cu_seqlens": []},
                     {"chunk_indices": [0, 0]}, {"epsilon": 0},
                     {"use_gate_in_kernel": True, "safe_gate": True,
                      "lower_bound": -6, "A_log": torch.zeros(1)}):
        try:
            recurrent_reference(one, one, one, one * 0, one, one, **override)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError(f"invalid input accepted: {override}")
    # The logarithm encoding changes saved gk, not the underlying recurrence.
    binary = chunk_reference(one, one, one, one * -.1, one, one, use_exp2=True)
    natural = chunk_reference(one, one, one, one * -.1, one, one, use_exp2=False)
    torch.testing.assert_close(binary[0], natural[0], rtol=0, atol=0)
    torch.testing.assert_close(binary[2] * math.log(2), natural[2], rtol=1e-14, atol=1e-14)
    unused_gate_options = chunk_reference(
        one, one, one, one * -.1, one, one, safe_gate=True,
        A_log=torch.zeros(1), dt_bias=torch.ones(1), use_gate_in_kernel=False)
    torch.testing.assert_close(binary[0], unused_gate_options[0], rtol=0, atol=0)
    report = {
        "seed": 20261117, "cases": count, "gate_dtype_matrix": args.gate_dtype_matrix, "invalid_inputs_rejected": rejected, "device": "cpu",
        "qkv_dtypes": ["bfloat16", "float16"], "K_equals_V": [64, 128],
        "layouts": ["BSND", "BNSD", "TND", "NTD"],
        "lengths": [1, 64, 65], "raw_gate_modes": ["preactivated", "softplus", "safe_sigmoid"],
        "fla_commit": FLA_COMMIT, "fla_naive_sha256": sha,
        "fla_source": f"https://github.com/fla-org/flash-linear-attention/blob/{FLA_COMMIT}/fla/ops/gdn2/naive.py",
        "cpu_chunk_vs_recurrent_max_abs_o_state": max_algebra,
        "cpu_chunk_vs_fla_naive_fp32_max_abs_o_state": max_upstream,
        "algebra_tolerance": {"rtol": 1e-10, "atol": 1e-11},
        "fla_naive_tolerance_candidate": {"rtol": 2e-4, "atol": 2e-6},
        "unused_raw_gate_options_ignored": True,
        "scope": "CPU algebra and original FLA naive only; no FLA Triton/NPU/L1/performance acceptance",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
