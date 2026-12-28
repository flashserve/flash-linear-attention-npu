#!/usr/bin/env python3
# Copyright (c) 2026 Tianjin University, Ltd.
"""Run only ChunkKdaBwdV2 on A6 (also usable on A5).

CPU generates consistent forward caches and FP64 recurrent/autograd gradients.
No ChunkKdaFwdV2 call is needed; recompute still uses FwdH inside backward V2.
By default this is a diagnostic comparison, not formal ATK precision acceptance.
Supply an externally confirmed --rtol/--atol pair for a mixed-tolerance check.
"""
import argparse
import math
from pathlib import Path
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("saved", "recompute", "both"), default="both")
    parser.add_argument("--layout", choices=("BSND", "BNSD", "TND", "NTD"), default="BSND")
    for name, default in (("batch", 1), ("heads", 8), ("tokens", 128), ("seed", 42),
                          ("device", 0), ("repeats", 1)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--cu-seqlens", help="host offsets, e.g. 0,0,33,129; requires batch=1")
    parser.add_argument("--rstd", action="store_true", help="saved q_hat/k_hat and L2Norm backward")
    parser.add_argument("--no-bias", action="store_true")
    for name in ("raw-dtype", "beta-dtype"):
        parser.add_argument("--" + name, choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--scale", type=float, default=128 ** -.5)
    parser.add_argument("--lower-bound", type=float, default=-.1)
    parser.add_argument("--cpu-only", action="store_true", help="prepare caches/oracle without torch_npu")
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--dump", type=Path, help="save CPU inputs, reference and each completed NPU result")
    parser.add_argument("--baseline", type=Path, help="require exact equality with a previous NPU --dump")
    args = parser.parse_args(argv)
    if args.baseline is not None:
        if args.cpu_only:
            parser.error("--baseline requires an NPU run")
        if args.dump is not None and args.dump.resolve() == args.baseline.resolve():
            parser.error("--dump must differ from --baseline")
    if min(args.batch, args.heads, args.tokens, args.repeats) <= 0 or args.device < 0:
        parser.error("batch/heads/tokens/repeats must be positive; device must be nonnegative")
    if args.mode != "saved" and (args.heads > 256 or args.heads % 8):
        parser.error("recompute requires heads <= 256 and heads % 8 == 0; use --mode saved otherwise")
    if not math.isfinite(args.scale) or not -5 <= args.lower_bound < 0:
        parser.error("scale must be finite and -5 <= lower-bound < 0")
    if (args.rtol is None) != (args.atol is None):
        parser.error("provide both --rtol and --atol")
    if args.rtol is not None and any(not math.isfinite(x) or x < 0 for x in (args.rtol, args.atol)):
        parser.error("rtol/atol must be finite and nonnegative")
    if args.cu_seqlens is not None:
        try:
            args.cu_seqlens = [int(x) for x in args.cu_seqlens.split(",")]
        except ValueError:
            parser.error("cu-seqlens must contain comma-separated integers")
        cu = args.cu_seqlens
        if (args.batch != 1 or len(cu) < 2 or cu[0] != 0 or cu[-1] != args.tokens
                or any(a > b for a, b in zip(cu, cu[1:]))):
            parser.error("cu-seqlens requires batch=1, nondecreasing offsets from 0 through tokens")
    elif args.layout in ("TND", "NTD"):
        if args.batch != 1:
            parser.error("packed layouts require batch=1")
        args.cu_seqlens = [0, args.tokens]
    args.chunk_indices = None if args.cu_seqlens is None else [
        value for seq, (lo, hi) in enumerate(zip(args.cu_seqlens, args.cu_seqlens[1:]))
        for local in range((hi - lo + 63) // 64) for value in (seq, local)]
    return args


def compare(torch, got, expected, label, args):
    if got.shape != expected.shape:
        raise RuntimeError(f"{label}: shape {tuple(got.shape)} != {tuple(expected.shape)}")
    actual, target = got.double(), expected.double()
    if not torch.isfinite(actual).all() or not torch.isfinite(target).all():
        raise RuntimeError(f"{label}: NaN/Inf")
    delta = actual - target
    print(f"[CMP] {label:20s} shape={tuple(got.shape)} dtype={got.dtype} "
          f"max_abs={delta.abs().max().item():.6g} "
          f"rmse={delta.square().mean().sqrt().item():.6g} "
          f"rel_l2={(delta.norm() / target.norm().clamp_min(1e-30)).item():.6g}", flush=True)
    if args.rtol is not None:
        torch.testing.assert_close(actual, target, rtol=args.rtol, atol=args.atol, equal_nan=False)


def load_baseline(torch, args, inputs, modes):
    baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
    for key in ("layout", "scale", "lower_bound", "cu_seqlens", "chunk_indices", "rstd"):
        if baseline["config"][key] != getattr(args, key):
            raise ValueError(f"baseline differs in {key}")
    torch.testing.assert_close(inputs, baseline["inputs"], rtol=0, atol=0)
    for mode in modes:
        if not baseline["actual"].get(mode):
            raise ValueError(f"baseline contains no {mode} NPU output")
    return {mode: baseline["actual"][mode][0] for mode in modes}


def run(args):
    import torch
    from bwd_reference import CACHE_NAMES, OUTPUT_NAMES, build_case, public_tensors

    torch.set_num_threads(1)
    print(f"[CASE] B={args.batch} H={args.heads} T={args.tokens} K=V=128 C=64 "
          f"layout={args.layout} mode={args.mode} rstd={args.rstd} seed={args.seed} "
          f"scale={args.scale} lower_bound={args.lower_bound} "
          f"cu={args.cu_seqlens} raw={args.raw_dtype} beta={args.beta_dtype} bias={not args.no_bias}", flush=True)
    print("[CPU] building caches and independent FP64 recurrent gradients", flush=True)
    start = time.perf_counter()
    data, caches, reference = build_case(args)
    inputs, reference = public_tensors(data, caches, reference, args.layout)
    for name, tensor in {**inputs, **reference}.items():
        if tensor is not None and not torch.isfinite(tensor).all():
            raise RuntimeError(f"CPU {name}: NaN/Inf")
    print(f"[CPU] ready in {time.perf_counter() - start:.2f}s; "
          "no NPU forward fused interface called", flush=True)
    modes = ("saved", "recompute") if args.mode == "both" else (args.mode,)
    baseline = load_baseline(torch, args, inputs, modes) if args.baseline is not None else None
    results = {}

    def save():
        if args.dump is not None:
            args.dump.parent.mkdir(parents=True, exist_ok=True)
            config = {n: str(x) if isinstance(x, Path) else x for n, x in vars(args).items()}
            torch.save(dict(config=config, inputs=inputs, original_q=data["q_original"],
                            original_k=data["k_original"], reference=reference, actual=results), args.dump)
            print(f"[DUMP] {args.dump}", flush=True)

    save()
    if args.cpu_only:
        for name, tensor in reference.items():
            if tensor is not None:
                print(f"[REF] {name}: shape={tuple(tensor.shape)} "
                      f"max_abs={tensor.abs().max().item():.6g}", flush=True)
        print("[DONE] CPU preparation only; no NPU operator executed", flush=True)
        return 0

    import torch_npu  # noqa: F401 -- registers the NPU device, only on this path.
    import fla_npu
    from fla_npu.ops.ascendc import npu_chunk_kda_bwd

    torch.npu.set_device(args.device)
    device_name = torch.npu.get_device_name(args.device)
    print(f"[NPU] device={device_name}; torch={torch.__version__}; fla_npu={fla_npu.__file__}", flush=True)
    if not any(name in device_name.lower() for name in ("950", "960")):
        raise RuntimeError("this script requires an A5/A6 device to exercise V2")
    # Resolve through the installed package's normal loader, without calling
    # any ACLNN function through ctypes or requiring a forward V2 symbol.
    libraries = fla_npu.load_ascendc_opapi_libraries()
    for library in libraries:
        print(f"[LIB] {library._name}", flush=True)
    for symbol in ("aclnnChunkKdaBwdV2GetWorkspaceSize", "aclnnChunkKdaBwdV2"):
        if not any(hasattr(lib, symbol) for lib in libraries):
            raise RuntimeError(f"missing backward symbol: {symbol}; check the installed backward run package")
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device(f"npu:{args.device}")
    device_inputs = {name: x.to(device) if x is not None else None for name, x in inputs.items()}
    torch.npu.synchronize()
    output_types = dict(dq=inputs["q"].dtype, dk=inputs["k"].dtype, dv=inputs["v"].dtype,
                        db=inputs["beta"].dtype, dg=inputs["raw_g"].dtype,
                        dA=torch.float32, dbias=torch.float32)
    failures = []
    for mode in modes:
        call_inputs = dict(device_inputs)
        if mode == "recompute":
            call_inputs.update({name: None for name in CACHE_NAMES})
        results[mode] = []
        for repeat in range(args.repeats):
            print(f"[NPU] {mode} {repeat + 1}/{args.repeats}: "
                  "ChunkKdaBwdV2 launch + synchronize", flush=True)
            start = time.perf_counter()
            outputs = npu_chunk_kda_bwd(
                **call_inputs, scale=args.scale, layout=args.layout,
                cu_seqlens=args.cu_seqlens, chunk_indices=args.chunk_indices,
                chunk_size=64, safe_gate=True, lower_bound=args.lower_bound,
                use_gate_in_kernel=True, disable_recompute=(mode == "saved"),
                use_exp2=True, state_v_first=False, implementation="optimized")
            torch.npu.synchronize()
            print(f"[NPU] {mode} synchronized in {time.perf_counter() - start:.2f}s", flush=True)
            if len(outputs) != len(OUTPUT_NAMES):
                raise RuntimeError(f"expected eight return slots, got {len(outputs)}")
            actual = {n: None if x is None else x.detach().cpu() for n, x in zip(OUTPUT_NAMES, outputs)}
            results[mode].append(actual)
            save()
            if baseline is not None:
                torch.testing.assert_close(actual, baseline[mode], rtol=0, atol=0)
                print(f"[CMP] {mode} matches baseline exactly", flush=True)
            if repeat:
                torch.testing.assert_close(actual, results[mode][0], rtol=0, atol=0)
            for name in OUTPUT_NAMES:
                got, want = actual[name], reference[name]
                if want is None:
                    if got is not None:
                        raise RuntimeError(f"{name}: expected None")
                    print(f"[CMP] {mode}/{name}: None", flush=True)
                    continue
                if got is None or got.dtype != output_types[name]:
                    raise RuntimeError(f"{name}: unexpected output dtype/None")
                try:
                    compare(torch, got, want, f"{mode}/{name}", args)
                except AssertionError as exc:
                    failures.append(f"{mode}/{repeat + 1}/{name}: {exc}")
    if args.mode == "both":
        print("[CMP] saved versus recompute (diagnostic, different cache rounding)", flush=True)
        for name in OUTPUT_NAMES:
            if reference[name] is not None:
                compare(torch, results["saved"][0][name], results["recompute"][0][name],
                        f"saved-recompute/{name}", argparse.Namespace(rtol=None))
    if failures:
        for failure in failures:
            print(f"[FAIL] {failure}", flush=True)
        return 1
    result = "requested mixed-tolerance checks passed" if args.rtol is not None else "diagnostic completed; no accuracy threshold applied"
    print(f"[DONE] {result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
