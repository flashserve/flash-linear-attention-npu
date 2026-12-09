"""Replay identical public inputs through ACLNN and <<<>>>.

This is a launch migration regression, independent of the existing ATK/CPU
accuracy suites. Run each case in its own process to isolate device errors.
The default acceptance criterion is exact equality of every finite output,
shape, dtype, None slot, alias and input mutation. No tolerance is inferred
from the observed differences. Optional tolerances must be supplied explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import torch


def fingerprint(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        digest.update(name.encode())
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu().contiguous()
            digest.update(str((tuple(cpu.shape), cpu.dtype)).encode())
            digest.update(cpu.view(torch.uint8).numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def cpu_copy(value):
    return value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value


def compare(got, expected, rtol, atol):
    if got is None or expected is None:
        return {"pass": got is None and expected is None, "none": expected is None}
    result = {"shape": list(got.shape), "dtype": str(got.dtype),
              "shape_match": got.shape == expected.shape, "dtype_match": got.dtype == expected.dtype}
    if not result["shape_match"] or not result["dtype_match"]:
        return dict(result, **{"pass": False})
    finite = bool(torch.isfinite(got).all() and torch.isfinite(expected).all())
    x, y = got.double(), expected.double()
    delta = (x - y).abs()
    result.update(finite=finite, bitwise_equal=torch.equal(got, expected),
        max_abs=float(delta.max()) if delta.numel() else 0.,
        relative_l2=float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(y).clamp_min(1e-300)),
        max_relative=float((delta / y.abs().clamp_min(1e-30)).max()) if delta.numel() else 0.)
    result["pass"] = finite and bool(torch.allclose(x, y, rtol=rtol, atol=atol))
    return result


def prepare(spec, device):
    """Freeze one case; backward caches come from one ACLNN forward call."""
    from fla_npu.ops import ascendc as api
    gen = torch.Generator().manual_seed(spec.get("seed", 20260911))
    b, hk, hv, t = [spec.get(n, d) for n, d in (("batch", 1), ("hk", 1), ("hv", 1), ("tokens", 64))]
    layout = spec.get("layout", "BNSD")
    op = spec["operator"]
    kda = op.startswith("kda")
    # The existing GDN public API retains B=1 for NTD/TND; KDA packs rank 3.
    packed = kda and layout in ("NTD", "TND")
    tm = layout in ("BSND", "TND")
    dtype = lambda n: getattr(torch, spec.get(n, "float32"))
    cu = spec.get("cu_seqlens")
    ci = None if cu is None else [n for seq, (a, z) in enumerate(zip(cu, cu[1:]))
        for chunk in range((z - a + 63) // 64) for n in (seq, chunk)]

    def uniform(shape, lo, hi, dt=torch.bfloat16):
        return (torch.rand(shape, generator=gen) * (hi - lo) + lo).to(dt)

    def token(x):
        return (x[0] if packed else x).contiguous()

    def model(x):
        return token(x if tm else x.transpose(1, 2))

    q, k = [model(uniform((b, t, hk, 128), -.1, .1)) for _ in range(2)]
    v = model(uniform((b, t, hv, 128), -.1, .1))
    beta_data = uniform((b, t, hv), 0., 1., dtype("beta_dtype"))
    beta = token(beta_data)
    flags = dict(scale=128 ** -.5, chunk_size=64, cu_seqlens=cu, chunk_indices=ci,
        layout=layout, use_exp2=spec.get("use_exp2", kda),
        state_v_first=spec.get("state_v_first", False))
    norm, sigmoid = spec.get("norm", False), spec.get("sigmoid", False)
    flags.update(use_qk_l2norm_in_kernel=norm, use_beta_sigmoid_in_kernel=sigmoid,
                 allow_neg_eigval=spec.get("negative", False))
    if kda:
        gate = spec.get("gate", op.endswith("bwd"))
        raw_tm = uniform((b, t, hv, 128), -1. if gate else -.02, 1. if gate else -.002,
                         dtype("gate_dtype"))
        g = model(raw_tm)
        extra = dict(A_log=uniform((hv,), -6., -2., torch.float32) if gate else None,
            dt_bias=uniform((hv * 128,), -2., 2., torch.float32) if gate and spec.get("bias", True) else None)
        flags.update(use_gate_in_kernel=gate, safe_gate=spec.get("safe_gate", gate),
                     lower_bound=spec.get("lower_bound", -5.))
        fwd = api.npu_chunk_kda_fwd
    else:
        # Negative per-token gates and effective beta use the established
        # forward executor's range. These inputs are never altered per backend.
        g = uniform((b, t, hv), -.02, -.002, dtype("gate_dtype"))
        extra = {}
        fwd = api.npu_chunk_gated_delta_rule_fwd
    initial = None
    if spec.get("initial_state", False):
        initial = uniform((len(cu) - 1 if cu else b, hv, 128, 128), -.02, .02, torch.float32)
    inputs = dict(q=q, k=k, v=v, g=g, beta=beta, initial_state=initial, **extra)
    if kda:
        inputs["beta"] = model(beta_data)
    forward_flags = dict(flags, output_final_state=spec.get("final_state", True),
        disable_recompute=spec.get("save", True),
        return_intermediate_states=spec.get("states", True))
    if op.endswith("fwd"):
        return fwd, inputs, forward_flags
    # Both backward candidates receive the same saved tensors. A direct
    # forward difference therefore cannot conceal a backward difference.
    os.environ["FLA_NPU_KERNEL_LAUNCH"] = "aclnn"
    device_inputs = {n: x.to(device) if isinstance(x, torch.Tensor) else x for n, x in inputs.items()}
    aux = {}
    if kda and (norm or sigmoid):
        leading = () if packed else (b,)
        for name, shape, dt in (
            ("q_hat_out", (*leading, hk, t, 128), q.dtype),
            ("k_hat_out", (*leading, hk, t, 128), q.dtype),
            ("q_rstd_out", (*leading, hk, t), torch.float32),
            ("k_rstd_out", (*leading, hk, t), torch.float32),
            ("beta_eff_out", (*leading, hv, t), torch.float32)):
            aux[name] = torch.empty(shape, dtype=dt, device=device)
    cached = fwd(**device_inputs, **dict(forward_flags, disable_recompute=True), **aux)
    torch.npu.synchronize()
    cached = [cpu_copy(x) for x in cached]
    do = token(uniform((b, t, hv, 128), -.1, .1))
    if kda:
        back = dict(q=q, k=k, v=v, beta=beta, gk=cached[2], Aqk=cached[3], Akk=cached[4],
            w=cached[5], qg=cached[7], kg=cached[8], v_new=cached[9], h=cached[10],
            d_o=do, raw_g=token(raw_tm), **extra)
        options = {n: x for n, x in flags.items() if n != "use_qk_l2norm_in_kernel"}
        options.update(disable_recompute=spec.get("save", True))
        if not options["disable_recompute"]:
            back.update({n: None for n in ("gk", "w", "qg", "kg", "v_new", "h")})
        if norm:
            back.update(q=cpu_copy(aux["q_hat_out"]), k=cpu_copy(aux["k_hat_out"]),
                        q_rstd=cpu_copy(aux["q_rstd_out"]), k_rstd=cpu_copy(aux["k_rstd_out"]))
        if sigmoid:
            back["beta_eff"] = cpu_copy(aux["beta_eff_out"])
        return api.npu_chunk_kda_bwd, back, options
    back = dict(q=cached[6] if norm else q, k=cached[7] if norm else k, v=v,
        g=cached[2], beta=cached[4] if sigmoid else beta, A=cached[3], d_o=do,
        initial_state=initial, q_rstd=cached[8], k_rstd=cached[9],
        beta_raw=beta if sigmoid else None)
    return api.npu_chunk_gated_delta_rule_bwd, back, flags


def execute(function, inputs, options, backend, device):
    os.environ["FLA_NPU_KERNEL_LAUNCH"] = backend
    if backend == "direct":
        from fla_npu.ops.ascendc._direct_runtime import runtime
        rt = runtime()
        rt.launches.clear()
        original = rt.tile
        def traced(op, ins, outs, attrs):
            def meta(x):
                return None if x is None else dict(shape=list(x.shape), dtype=str(x.dtype))
            print(json.dumps(dict(tiler=op, inputs=list(map(meta, ins)),
                outputs=list(map(meta, outs)), attrs=attrs)), flush=True)
            return original(op, ins, outs, attrs)
        rt.tile = traced
    actual = {n: x.to(device).clone() if isinstance(x, torch.Tensor) else x for n, x in inputs.items()}
    torch.npu.synchronize()
    input_hash = fingerprint(actual)
    before = torch.npu.memory_allocated(device)
    torch.npu.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        outputs = function(**actual, **options)
        torch.npu.synchronize()
    finally:
        if backend == "direct":
            rt.tile = original
    elapsed = time.perf_counter() - start
    aliases = [[n for n, x in actual.items() if isinstance(x, torch.Tensor)
                and x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()]
               if isinstance(y, torch.Tensor) else [] for y in outputs]
    result = dict(input_sha256=input_hash, elapsed_seconds=elapsed,
        peak_increment_bytes=torch.npu.max_memory_allocated(device) - before,
        aliases=aliases, outputs=[cpu_copy(x) for x in outputs],
        inputs_after={n: cpu_copy(x) for n, x in actual.items() if isinstance(x, torch.Tensor)})
    if backend == "direct":
        from fla_npu.ops.ascendc._direct_runtime import runtime
        result["launches"] = list(runtime().launches)
    return result


def run_case(spec, out, device, rtol=0., atol=0.):
    report = dict(case=spec, baseline="existing public ACLNN", rtol=rtol, atol=atol,
        device=torch.npu.get_device_name(device), torch=torch.__version__, status="PREPARE_ERROR")
    artifacts = {}
    try:
        function, inputs, options = prepare(spec, device)
        artifacts.update(inputs=inputs, options=options)
        report["status"] = "BASELINE_ERROR"
        baseline = execute(function, inputs, options, "aclnn", device)
        artifacts["aclnn"] = baseline
        report["aclnn"] = {n: x for n, x in baseline.items() if n not in ("outputs", "inputs_after")}
        report["status"] = "DIRECT_ERROR"
        direct = execute(function, inputs, options, "direct", device)
        artifacts["direct"] = direct
        report["direct"] = {n: x for n, x in direct.items() if n not in ("outputs", "inputs_after")}
        report["identical_inputs"] = baseline["input_sha256"] == direct["input_sha256"]
        report["output_count_match"] = len(baseline["outputs"]) == len(direct["outputs"])
        report["outputs"] = [compare(x, y, rtol, atol)
                             for x, y in zip(direct["outputs"], baseline["outputs"])]
        report["inputs_after"] = {n: compare(direct["inputs_after"][n], y, 0., 0.)
                                   for n, y in baseline["inputs_after"].items()}
        report["alias_match"] = direct["aliases"] == baseline["aliases"]
        passed = (report["identical_inputs"] and report["output_count_match"] and report["alias_match"]
            and all(x["pass"] for x in report["outputs"] + list(report["inputs_after"].values())))
        report["status"] = "PASS" if passed else "MISMATCH"
    except Exception:
        if "aclnn" not in artifacts and report["status"] != "PREPARE_ERROR":
            report["status"] = "BASELINE_ERROR"
        report["error"] = traceback.format_exc()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(artifacts, out / "tensors.pt")
    def json_safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {n: json_safe(x) for n, x in value.items()}
        if isinstance(value, list):
            return [json_safe(x) for x in value]
        return value
    text = json.dumps(json_safe(report), indent=2, allow_nan=False)
    (out / "comparison.json").write_text(text + "\n")
    print(text, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", type=Path, help="One JSON public-call specification")
    source.add_argument("--matrix", type=Path, help="Directory generated by make_matrix.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=0.)
    parser.add_argument("--atol", type=float, default=0.)
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device(f"npu:{args.device}")
    if args.case:
        report = run_case(json.loads(args.case.read_text()), args.out, device, args.rtol, args.atol)
        return 0 if report["status"] == "PASS" else 1
    summaries = []
    # Batch mode amortizes package loading. A failed/device-error case can
    # always be replayed with --case in a fresh process.
    for name in json.loads((args.matrix / "index.json").read_text()):
        spec = json.loads((args.matrix / (name + ".json")).read_text())
        report = run_case(spec, args.out / name, device, args.rtol, args.atol)
        summaries.append(dict(id=name, status=report["status"]))
        (args.out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    return 0 if all(r["status"] == "PASS" for r in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
