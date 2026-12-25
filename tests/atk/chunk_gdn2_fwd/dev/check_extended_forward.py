"""Exercise the extended AscendC forward against the independent CPU references."""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_forward_checklist_reference import DTYPES, KVS, physical
from cpu_reference import chunk_reference, recurrent_reference


OUTPUTS = ("attn_out", "final_state", "gk", "Aqk", "Akk", "w", "u", "qg", "kg", "v_new", "h")


def device_options(options):
    return {key: (value.npu() if isinstance(value, torch.Tensor) and key != "cu_seqlens_cpu" else value)
            for key, value in options.items()}


def make_inputs(index, k_dim, v_dim, dtype, layout, cu, reset, *, capacity=None):
    B = 1 if cu is not None else 2
    S = capacity if capacity is not None else (65 if cu is None else cu[-1] + 2)
    heads = 1 if index % 2 == 0 else 3
    rng = torch.Generator().manual_seed(20261210 + index)
    shape_k = (B, S, heads, k_dim)
    shape_v = (B, S, heads, v_dim)
    q, k = [torch.nn.functional.normalize(torch.randn(shape_k, generator=rng), dim=-1).to(dtype)
            for _ in range(2)]
    v = (torch.randn(shape_v, generator=rng) * .2).to(dtype)
    g = -torch.rand(shape_k, generator=rng) * .15
    b = torch.rand(shape_k, generator=rng).bfloat16()
    w = torch.rand(shape_v, generator=rng).half()
    if reset:
        g[:, 4::16, :, ::2] = -1000
    if cu is not None:
        for x in (q, k, v, g, b, w):
            x[:, cu[-1]:] = torch.nan
    inputs = (*(physical(x, layout) for x in (q, k, v)),
              *(x.squeeze(0) if cu is not None else x for x in (g, b, w)))
    nseq = len(cu)-1 if cu is not None else B
    h0 = torch.randn(nseq, heads, k_dim, v_dim, generator=rng) * .01
    state_v_first = index % 2 == 1
    opts = {"layout": layout, "state_v_first": state_v_first,
            "use_qk_l2norm_in_kernel": index % 3 == 1,
            "use_exp2": index % 4 != 2,
            "initial_state": h0.transpose(-1, -2) if state_v_first else h0}
    if cu is not None:
        opts["cu_seqlens"] = torch.tensor(cu, dtype=torch.int64)
        opts["cu_seqlens_cpu"] = opts["cu_seqlens"].clone()
    if not reset:
        valid = cu[-1] if cu is not None else S
        if index % 4:
            g[:, :valid:8] = 80.0
            g[:, 1:valid:8] = -80.0
        if index % 4 == 1:
            opts.update(use_gate_in_kernel=True, safe_gate=True)
        elif index % 4 == 2:
            opts.update(use_gate_in_kernel=True, A_log=torch.zeros(heads),
                        dt_bias=torch.linspace(-.1, .1, heads*k_dim))
        elif index % 4 == 3:
            opts.update(use_gate_in_kernel=True, lower_bound=-2.)
    return inputs, opts


def check(index, k_dim, v_dim, dtype, layout, cu, reset, capacity=None, *, legacy=False):
    inputs, opts = make_inputs(index, k_dim, v_dim, dtype, layout, cu, reset,
                              capacity=capacity)
    if legacy:
        opts["use_exp2"] = True
        opts["use_qk_l2norm_in_kernel"] = k_dim == 128
    diagnostic = {
        torch.float32: dict(rtol=2.e-5, atol=3.e-6),
        torch.bfloat16: dict(rtol=8.e-3, atol=5.e-4),
        torch.float16: dict(rtol=1.e-3, atol=5.e-5),
    }[dtype]
    if legacy:
        diagnostic = dict(rtol=1.e-2, atol=7.e-4)
    ref_opts = dict(opts, upstream_gate=True)
    golden = chunk_reference(*inputs, **ref_opts)
    recursive = recurrent_reference(*inputs, **ref_opts)
    for slot in (0, 1):
        torch.testing.assert_close(recursive[slot], golden[slot], rtol=1.e-10, atol=1.e-11)
    npu_inputs = tuple(x.npu() for x in inputs)
    npu_opts = device_options(opts)
    packed_layout = layout in ("TND", "NTD")
    with torch.inference_mode():
        dut = npu_chunk_gdn2_fwd(*npu_inputs, output_final_state=True,
                                disable_recompute=True, **npu_opts)
        torch.npu.synchronize()
        attn, state, *_, h, _ = npu_chunk_gdn2_fwd(
            *npu_inputs, output_final_state=True, return_intermediate_states=True, **npu_opts)
        for x, y in ((attn, dut[0]), (state, dut[1]), (h, dut[10])):
            torch.testing.assert_close(x.cpu(), y.cpu(), rtol=0, atol=0)
    results = {}
    for slot, (name, expected) in enumerate(zip(OUTPUTS, golden)):
        actual = dut[slot].cpu()
        expected_type = torch.float32 if slot in (1, 2) else dtype
        assert actual.dtype == expected_type and actual.shape == expected.shape, name
        torch.testing.assert_close(actual.double(), expected.to(actual.dtype).double(),
                                   msg=lambda msg: f"{name}: {msg}", **diagnostic)
        results[name] = 0.0 if actual.numel() == 0 else (actual.double() - expected).abs().max().item()
    if cu is not None:
        axis = 0 if packed_layout else 1
        invalid = dut[0].narrow(axis, cu[-1], dut[0].shape[axis] - cu[-1])
        assert not torch.count_nonzero(invalid).item()
        for i, (begin, end) in enumerate(zip(cu, cu[1:])):
            if begin == end:
                torch.testing.assert_close(dut[1][i].cpu(), opts["initial_state"][i], rtol=0, atol=0)
    return {"max_abs": results, "layout": layout, "case": index, "k": k_dim, "v": v_dim,
            "dtype": str(dtype), "cu": cu, "reset": reset, "legacy": legacy}


def check_causality_and_gva():
    rng = torch.Generator().manual_seed(20261211)
    B, S, HK, HV, K, V = 1, 9, 1, 3, 48, 32
    q, k = [torch.randn(B, S, HK, K, generator=rng) * .1 for _ in range(2)]
    v = torch.randn(B, S, HV, V, generator=rng) * .1
    g = -torch.rand(B, S, HV, K, generator=rng)
    b = torch.rand(B, S, HV, K, generator=rng)
    w = torch.rand(B, S, HV, V, generator=rng)
    inputs = (q, k, v, g, b, w)
    options = dict(use_qk_l2norm_in_kernel=True)
    cpu = recurrent_reference(*inputs, **options)
    q_hat = torch.empty(B, HK, S, K, device="npu")
    k_hat = torch.empty_like(q_hat)
    q_rstd = torch.empty(B, HK, S, device="npu")
    k_rstd = torch.empty_like(q_rstd)
    pristine = tuple(x.npu() for x in inputs)
    changed = [x.clone() for x in inputs]
    for x in changed:
        x[:, 4:] *= .25
    changed = tuple(x.npu() for x in changed)
    with torch.inference_mode():
        result = npu_chunk_gdn2_fwd(*pristine, output_final_state=True, q_hat_out=q_hat,
                                   k_hat_out=k_hat, q_rstd_out=q_rstd, k_rstd_out=k_rstd, **options)
        perturbed = npu_chunk_gdn2_fwd(*changed, **options)
        zero = npu_chunk_gdn2_fwd(*pristine, scale=0., output_final_state=True, **options)
        torch.npu.synchronize()
    for t, expected in zip(result[:2], cpu):
        torch.testing.assert_close(t.cpu().double(), expected, rtol=2.e-5, atol=3.e-6)
    torch.testing.assert_close(result[0][:, :4].cpu(), perturbed[0][:, :4].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(result[1].cpu(), zero[1].cpu(), rtol=0, atol=0)
    assert not torch.count_nonzero(zero[0]).item()
    for src, hat, rstd in ((q, q_hat, q_rstd), (k, k_hat, k_rstd)):
        inverse = (src.transpose(1, 2).square().sum(-1) + 1.e-6).rsqrt()
        torch.testing.assert_close(rstd.cpu(), inverse)
        torch.testing.assert_close(hat.cpu(), src.transpose(1, 2)*inverse.unsqueeze(-1))
    return {"case": "causal_gva_norm", "success": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--group", choices=("smoke", "matrix", "legacy"), default="smoke")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    if args.group == "smoke":
        cases = [(0, 48, 32, torch.float32, "BSND", None, False, 2),
                 (1, 32, 48, torch.bfloat16, "NTD", [0, 0, 5, 5], True, 8),
                 (2, 64, 128, torch.float32, "TND", [0, 0, 0], False, 4),
                 (3, 48, 32, torch.float32, "TND", [0, 0, 0], False, 0)]
    elif args.group == "legacy":
        cases = [(i, d, d, dtype, "BSND", None, True, 65)
                 for i, (d, dtype) in enumerate([(64, torch.bfloat16), (64, torch.float16),
                                               (128, torch.bfloat16)])]
    else:
        cases = []
        layouts = ("BSND", "TND", "BNSD", "NTD")
        for i, (k_dim, v_dim) in enumerate(KVS):
            for j, dtype in enumerate(DTYPES):
                index = i*len(DTYPES)+j
                layout = layouts[index % 4]
                cu = [0, 0, 1, 1, 66, 66] if layout in ("TND", "NTD") else None
                if dtype != torch.float32 and k_dim == v_dim and k_dim in (64, 128) and cu is None:
                    cu = [0, 0, 1, 66]
                cases.append((index, k_dim, v_dim, dtype, layout, cu, index % 5 == 0, None))
    records = []
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        print("RUN", case, flush=True)
        try:
            records.append(check(*case, legacy=args.group == "legacy"))
        except Exception as exc:
            records.append({"case": case[0], "error": str(exc)})
        args.report.write_text(json.dumps(records, indent=2) + "\n")
    if args.group == "smoke":
        try:
            records.append(check_causality_and_gva())
        except Exception as exc:
            records.append({"case": "causal_gva_norm", "error": str(exc)})
        args.report.write_text(json.dumps(records, indent=2) + "\n")
    failed = sum("error" in record for record in records)
    print(f"EXTENDED_FORWARD {len(records)-failed}/{len(records)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
