"""Check the forward checklist golden on CPU against a pinned FLA naive.py."""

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

KVS = [(32, 32), (64, 64), (128, 128), (256, 256), (48, 32),
       (32, 48), (128, 64), (64, 128), (64, 32), (128, 256)]
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
LENGTHS = [1, 15, 63, 64, 65, 70, 100, 128, 160, 256]
FP64_TOL = dict(rtol=1e-10, atol=1e-11)
FP32_TOL = dict(rtol=2e-4, atol=2e-6)


def physical(x, layout):
    if layout == "BNSD":
        return x.transpose(1, 2)
    if layout == "TND":
        return x.squeeze(0)
    if layout == "NTD":
        return x.squeeze(0).transpose(0, 1)
    return x


def make_case(index, K, V, dtype, *, packed, rng):
    head = 1 + index % 3
    B, S = (1, 136) if packed else (1 + index % 2, LENGTHS[index % len(LENGTHS)])
    cu = [0, 0, 1, 1, 64, 129, 129] if packed else None
    shape = (B, S, head, K)
    value_shape = (B, S, head, V)
    q, k = [torch.nn.functional.normalize(torch.randn(shape, generator=rng), dim=-1).to(dtype)
            for _ in range(2)]
    v = (torch.randn(value_shape, generator=rng) * .2).to(dtype)
    gates = (
        -torch.rand(shape, generator=rng) * .15,
        torch.rand(shape, generator=rng).to(dtype),
        torch.rand(value_shape, generator=rng).to(dtype),
    )
    layout = ("BSND", "BNSD", "TND", "NTD")[index % 4] if packed else ("BSND", "BNSD")[index % 2]
    opts = dict(layout=layout, cu_seqlens=cu, upstream_gate=True,
                state_v_first=bool(index % 2),
                use_qk_l2norm_in_kernel=index % 4 == 0,
                scale=(None, 0., .375)[index % 3])
    if packed:
        opts["cu_seqlens_cpu"] = torch.tensor(cu, dtype=torch.long)
    seqs = [(b, 0, S) for b in range(B)] if cu is None else list(
        (0, begin, end) for begin, end in zip(cu, cu[1:]))
    initial = None if index % 4 == 3 else torch.randn(len(seqs), head, K, V, generator=rng) * .01
    opts["initial_state"] = initial.transpose(-1, -2) if initial is not None and opts["state_v_first"] else initial
    activation = index % 5
    g, b, w = gates
    if activation == 0:
        g[:, ::4] = 0
        g[:, 1::13, :, ::2] = -1000
    else:
        g = g * 4 - 1
        opts["use_gate_in_kernel"] = True
        if activation in (1, 3):
            opts["A_log"] = torch.linspace(-1, 0., head)
        if activation in (1, 2):
            opts["dt_bias"] = torch.linspace(-.1, .1, head * K)
        if activation != 1:
            opts["lower_bound"] = {2: -5., 3: -2., 4: -.01}[activation]
            opts["safe_gate"] = activation != 3
            g[:, ::15] = 80
            g[:, 1::15] = -80
    if index % 2 == 0:
        g = g.to(dtype)
    canonical = (q, k, v, g, b, w)
    inputs = (*[physical(x, layout) for x in canonical[:3]],
              *[x.squeeze(0) if packed else x for x in canonical[3:]])
    return canonical, inputs, opts, seqs


def naive_outputs(oracle, data, opts, seqs):
    q, k, v, g, b, w = (t.float() for t in data)
    if opts["use_qk_l2norm_in_kernel"]:
        q, k = (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
    if opts.get("use_gate_in_kernel"):
        if "dt_bias" in opts:
            g = g + opts["dt_bias"].reshape(g.shape[-2:])
        coef = opts["A_log"].exp().unsqueeze(-1) if "A_log" in opts else 1.
        bound = opts.get("lower_bound")
        if opts.get("safe_gate") and bound is None:
            bound = -5.
        if bound is not None:
            g = bound * torch.special.expit(coef * g)
        else:
            g = -coef * torch.logaddexp(torch.zeros_like(g), g)
    initial = opts["initial_state"]
    if initial is None:
        initial = torch.zeros(len(seqs), k.shape[2], k.shape[-1], v.shape[-1])
    elif opts["state_v_first"]:
        initial = initial.transpose(-1, -2)
    states = initial.clone()
    rows, pre_states = [], []
    for seq, (batch, begin, end) in enumerate(seqs):
        for start in range(begin, end, 64):
            stop = min(end, start + 64)
            pre_states.append(states[seq].clone())
            out, state = oracle(*(t[batch:batch+1, start:stop] for t in (q, k, v, g, b, w)),
                                scale=opts["scale"], initial_state=states[seq:seq+1],
                                output_final_state=True)
            states[seq] = state[0]
            rows.append(out.flatten(0, 1))
    h = torch.stack(pre_states)
    if opts["state_v_first"]:
        states, h = states.transpose(-1, -2), h.transpose(-1, -2)
    return torch.cat(rows).double(), states.double(), h.double()


def check_packed_boundaries():
    q, v = torch.ones(1, 64, 1, 32), torch.ones(1, 64, 1, 48)
    h0 = torch.randn(2, 1, 32, 48, generator=torch.Generator().manual_seed(8))
    inputs = (q, q, v, torch.zeros_like(q[0]), torch.zeros_like(q[0]), v[0])
    o, ht, *_, h, _ = chunk_reference(*inputs, cu_seqlens=[0, 16, 64], initial_state=h0)
    assert h.shape == (1, 2, 1, 32, 48)
    torch.testing.assert_close(h[0], h0.double(), rtol=0, atol=0)
    # Closed form with zero erase/decay and unit K, q, V and write.
    torch.testing.assert_close(ht[0], h0[0].double() + 16, rtol=0, atol=0)
    torch.testing.assert_close(ht[1], h0[1].double() + 48, rtol=0, atol=0)
    first_token = (h0.double() + 1).sum(-2) * (32 ** -0.5)
    torch.testing.assert_close(o[0, [0, 16]], first_token, **FP64_TOL)
    safe_opts = dict(cu_seqlens=[0, 16, 64], initial_state=h0,
                     upstream_gate=True, use_gate_in_kernel=True, safe_gate=True)
    implicit = chunk_reference(*inputs, **safe_opts)
    explicit = chunk_reference(*inputs, **safe_opts, lower_bound=-5.0)
    for lhs, rhs in zip(implicit[:11], explicit[:11]):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    torch.testing.assert_close(implicit[2][0, 0, 0, 0],
                               torch.tensor(-2.5 / math.log(2), dtype=torch.float64))
    rejected = 0
    for opts, msg in (
        (dict(cu_seqlens_cpu=[0, 15, 64]), "mirror"),
        (dict(use_gate_in_kernel=True), "A_log"),
        (dict(use_gate_in_kernel=True, safe_gate=True, lower_bound=0), "lower_bound"),
        (dict(chunk_size=32), "chunk_size"),
    ):
        try:
            chunk_reference(*inputs, cu_seqlens=[0, 16, 64], upstream_gate=True, **opts)
        except ValueError as exc:
            assert msg in str(exc)
            rejected += 1
        else:
            raise AssertionError(f"expected rejection: {opts}")
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fla-naive", required=True, type=Path)
    parser.add_argument("--sha256", required=True, help="Expected SHA256 of the pinned naive.py")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.fla_naive.read_bytes()).hexdigest()
    if digest != args.sha256:
        raise ValueError("FLA naive.py SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("fla_gdn2_naive", args.fla_naive)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    oracle = module.naive_recurrent_gdn2
    torch.set_num_threads(1)
    seed = 20261209
    rng = torch.Generator().manual_seed(seed)
    results = []
    for index, (K, V) in enumerate(KVS):
        for slot, dtype in enumerate(DTYPES):
            for packed in (False, True):
                counter = index + 2 * slot + int(packed)
                data, inputs, opts, seqs = make_case(counter, K, V, dtype, packed=packed, rng=rng)
                o, ht, *_tail, h, _ = chunk_reference(*inputs, **opts)
                direct, direct_ht = recurrent_reference(*inputs, **opts)
                torch.testing.assert_close(o, direct, **FP64_TOL)
                torch.testing.assert_close(ht, direct_ht, **FP64_TOL)
                expected = naive_outputs(oracle, data, opts, seqs)
                valid = data[0].shape[1] if not packed else opts["cu_seqlens"][-1]
                actual = (o.reshape(-1, *o.shape[-2:])[:valid] if packed
                          else o.flatten(0, 1), ht, h.flatten(0, 1) if opts["layout"] in {"BSND", "BNSD"} else h)
                for value, gold in zip(actual, expected):
                    torch.testing.assert_close(value, gold, **FP32_TOL)
                if packed:
                    # Three empty sequences at the beginning, middle and end.
                    empty = [i for i, (_, begin, end) in enumerate(seqs) if begin == end]
                    original = opts["initial_state"]
                    preserved = torch.zeros_like(ht[empty]) if original is None else original[empty].double()
                    torch.testing.assert_close(ht[empty], preserved, rtol=0, atol=0)
                    poisoned = [x.clone() for x in data]
                    for x in poisoned:
                        x[:, valid:] = float("nan")
                    other = (*[physical(x, opts["layout"]) for x in poisoned[:3]],
                             *[x.squeeze(0) for x in poisoned[3:]])
                    checks = chunk_reference(*other, **opts)
                    for lhs, rhs in zip(checks[:11], (o, ht, *_tail, h)):
                        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
                if opts["scale"] == 0.:
                    assert torch.count_nonzero(o).item() == 0
                results.append(dict(K=K, V=V, dtype=str(dtype), gate_dtype=str(data[3].dtype),
                                    layout=opts["layout"], packed=packed,
                                    max_abs={key: (a-b).abs().max().item()
                                             for key, a, b in zip(("attn_out", "final_state", "h"), actual, expected)}))

    # Compare a sub-chunk prefix on the same dense call after changing its future.
    _, inputs, opts, _ = make_case(4, 48, 32, torch.float32, packed=False, rng=rng)
    changed = tuple(torch.cat((x[:, :17], x[:, 17:] * .5), dim=1) for x in inputs)
    baseline = chunk_reference(*inputs, **opts)[0]
    perturbed = chunk_reference(*changed, **opts)[0]
    torch.testing.assert_close(baseline[:, :17], perturbed[:, :17], **FP64_TOL)
    rejected = check_packed_boundaries()
    report = dict(scope="CPU golden only", seed=seed, source_sha256=digest,
                  fp64_tolerance=FP64_TOL, fp32_alignment_tolerance=FP32_TOL,
                  case_count=len(results), prefix_causality=True,
                  packed_subchunks_closed_form=True, safe_gate_default_minus5_matches=True,
                  invalid_cases_rejected=rejected, cases=results)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(results)} cases, packed sub-chunks, prefix causality and {rejected} negative checks passed")


if __name__ == "__main__":
    main()
