"""Run fixed, external FLA Triton Ascend and save CPU/reference tensors.

This is a reference-environment probe, never a GDN2 AscendC DUT/fallback.
No precision threshold is inferred from the observed errors.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fla-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dim", type=int, choices=(64, 128), default=64)
    parser.add_argument("--lengths", type=int, nargs="+", default=[16],
                        help="One dense length, or multiple packed sequence lengths")
    parser.add_argument("--qkv-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--gate-mode", choices=("activated", "softplus", "safe"),
                        default="activated", help="Use original FLA raw-g activation when selected")
    parser.add_argument("--packed", action="store_true", help="Pass cu even for one sequence")
    parser.add_argument("--state-v-first", action="store_true")
    parser.add_argument("--no-initial-state", action="store_true")
    parser.add_argument("--trace-stages", action="store_true",
                        help="Synchronize each external FLA stage for timeout diagnosis")
    parser.add_argument("--drop-unsupported-ubuf-option", action="store_true")
    parser.add_argument("--disable-unit-flag", action="store_true",
                        help="Diagnostic reference adapter: disable FwdH compile scheduling option")
    parser.add_argument("--save-intermediates", action="store_true",
                        help="Save FLA and independent CPU chunk/WY intermediates")
    args = parser.parse_args()
    if args.heads <= 0 or any(length <= 0 for length in args.lengths):
        parser.error("heads and reference sequence lengths must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir must be empty; preserve previous inputs and reports")
    root = args.fla_root.resolve()
    forward = root / "fla/ops/gdn2/chunk_fwd.py"
    # Fixed version, checked before importing any external reference modules.
    expected_naive_sha = "6a65805401eb300df85b6297611a0dd158dd183423cf2bcd5e0f0ecdde3e9e7a"
    if hashlib.sha256((root / "fla/ops/gdn2/naive.py").read_bytes()).hexdigest() != expected_naive_sha:
        raise ValueError("FLA source does not match the pinned naive reference")
    if not forward.is_file():
        raise ValueError("--fla-root must be the original FLA source checkout")
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch
    import torch_npu  # noqa: F401
    from cpu_reference import recurrent_reference

    sys.path.insert(0, str(root))
    module = importlib.import_module("fla.ops.gdn2.chunk_fwd")
    if Path(inspect.getfile(module.chunk_gdn2_fwd)).resolve() != forward:
        raise RuntimeError("FLA was resolved from a different source tree")
    fwd_h = importlib.import_module("fla.ops.common.backends.triton_ascend.chunk_delta_h")
    adaptations = []
    if args.drop_unsupported_ubuf_option:
        from triton.backends.ascend.compiler import NPUOptions
        if "enable_ubuf_saving" not in NPUOptions.__dataclass_fields__:
            original = fwd_h._FWD_H_COMPILE.pop("enable_ubuf_saving", None)
            if original is not None:
                adaptations.append({"compile_option": "enable_ubuf_saving", "original": original,
                                    "change": "omitted for older compiler; formulas unchanged"})
    if args.disable_unit_flag:
        original = fwd_h._FWD_H_COMPILE.get("unit_flag")
        fwd_h._FWD_H_COMPILE["unit_flag"] = False
        adaptations.append({"compile_option": "unit_flag", "original": original,
                            "change": "False for diagnostic reference; scheduling differs, formulas unchanged"})

    torch.set_num_threads(1)
    torch.manual_seed(20261117)
    torch.npu.set_device(args.device)
    if args.trace_stages:
        import faulthandler
        from triton.runtime.jit import JITFunction
        faulthandler.dump_traceback_later(30, repeat=True)

        def compile_begin(**details):
            print(f"COMPILE_BEGIN {details['fn'].name}", flush=True)
            return False

        def compile_done(**details):
            print(f"COMPILE_DONE {details['fn'].name}", flush=True)
            return False

        JITFunction.cache_hook = compile_begin
        JITFunction.compiled_hook = compile_done
        def traced(name, function):
            def call(*values, **options):
                print(f"STAGE_BEGIN {name}", flush=True)
                output = function(*values, **options)
                torch.npu.synchronize()
                print(f"STAGE_DONE {name}", flush=True)
                return output
            return call
        for name in ("chunk_local_cumsum", "kda_gate_chunk_cumsum", "chunk_gdn2_fwd_intra",
                     "chunk_gated_delta_rule_fwd_h", "chunk_gla_fwd_o_gk"):
            setattr(module, name, traced(name, getattr(module, name)))
        for name in ("_prepare_fwd_g_gates", "_prepare_fwd_gk_last_exp",
                     "_select_fwd_h_tiles", "_launch_core_grid"):
            setattr(fwd_h, name, traced(name, getattr(fwd_h, name)))
    shape = (1, sum(args.lengths), args.heads, args.dim)
    dtype = getattr(torch, args.qkv_dtype)
    q = torch.nn.functional.normalize(torch.randn(shape), dim=-1).to(dtype)
    k = torch.nn.functional.normalize(torch.randn(shape), dim=-1).to(dtype)
    v = torch.randn(shape).to(dtype) * .2
    g = -torch.rand(shape) * .1 - .01
    raw_gate = args.gate_mode != "activated"
    gate_options = {}
    if raw_gate:
        g = torch.randn(shape) * .3 - 2
        gate_options = dict(use_gate_in_kernel=True,
                            safe_gate=args.gate_mode == "safe",
                            lower_bound=-5. if args.gate_mode == "safe" else None,
                            A_log=torch.randn(args.heads) * .1 - 1,
                            dt_bias=torch.randn(args.heads * args.dim) * .05)
    b, write = torch.rand(shape), torch.rand(shape)
    initial = torch.randn(len(args.lengths), args.heads, args.dim, args.dim) * .01
    if args.no_initial_state:
        initial = None
    if args.state_v_first and initial is not None:
        initial = initial.transpose(-1, -2).contiguous()
    cu = None
    if args.packed or len(args.lengths) > 1:
        cu = [0]
        for length in args.lengths:
            cu.append(cu[-1] + length)
    scale = args.dim ** -.5
    cpu_gates = tuple(t.squeeze(0) if cu is not None else t for t in (g, b, write))
    data = dict(q=q, k=k, v=v, g=cpu_gates[0], b_gate=cpu_gates[1],
                w_gate=cpu_gates[2], initial_state=initial,
                cu_seqlens=cu, scale=scale, state_v_first=args.state_v_first,
                **gate_options)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output_dir / "inputs.pt")
    expected = recurrent_reference(**data)
    initial_before = initial.clone() if initial is not None else None
    device_inputs = [t.npu() for t in (q, k, v, g, b, write)]
    print("REFERENCE_CALL_BEGIN", flush=True)
    start = time.monotonic()
    device_initial = initial.npu() if initial is not None else None
    result = module.chunk_gdn2_fwd(
        *device_inputs, scale=scale, initial_state=device_initial,
        cu_seqlens=None if cu is None else torch.tensor(cu, dtype=torch.int64).npu(),
        cu_seqlens_cpu=None if cu is None else torch.tensor(cu, dtype=torch.int64),
        state_v_first=args.state_v_first,
        output_final_state=True, disable_recompute=True,
        **{name: value.npu() if torch.is_tensor(value) else value
           for name, value in gate_options.items()})
    torch.npu.synchronize()
    elapsed = time.monotonic() - start
    if args.trace_stages:
        faulthandler.cancel_dump_traceback_later()
    print("REFERENCE_CALL_DONE", flush=True)
    stats = {}
    for name, actual, golden in zip(("attn_out", "final_state"), result[:2], expected):
        actual = actual.cpu()
        torch.save(actual, args.output_dir / f"{name}_fla.pt")
        torch.save(golden, args.output_dir / f"{name}_cpu_fp64.pt")
        diff = (actual.double() - golden).abs()
        stats[name] = {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
                       "fla_dtype": str(actual.dtype), "finite": bool(torch.isfinite(actual).all())}
    intermediate_stats = {}
    if args.save_intermediates:
        from cpu_reference import chunk_reference
        cpu = chunk_reference(**data)
        names = ("attn_out", "final_state", "gk", "Aqk", "Akk", "w", "u", "qg", "kg", "v_new", "h")
        for slot in range(2, len(names)):
            name = names[slot]
            actual, golden = result[slot].cpu(), cpu[slot]
            # FLA token tensors are BSND; our CPU tensors are head-major.
            if name != "h":
                actual = actual.transpose(1, 2)
            if name in {"Aqk", "Akk"}:
                # Columns outside the current chunk are not part of the contract.
                valid = torch.zeros(shape[1], 64, dtype=torch.bool)
                start = 0
                for length in args.lengths:
                    for offset in range(0, length, 64):
                        m = min(64, length - offset)
                        valid[start+offset:start+offset+m, :m] = True
                    start += length
                valid = valid.unsqueeze(0).unsqueeze(0).expand(1, args.heads, -1, -1)
                actual, golden = actual[valid], golden[valid]
            if actual.shape != golden.shape:
                raise ValueError(f"{name}: incompatible shapes {actual.shape}/{golden.shape}")
            torch.save(actual, args.output_dir / f"{name}_fla.pt")
            torch.save(golden, args.output_dir / f"{name}_cpu_fp64.pt")
            diff = (actual.double() - golden).abs()
            rounded = golden.to(actual.dtype).double()
            intermediate_stats[name] = {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
                                        "rounding_floor_max_abs": (rounded - golden).abs().max().item(),
                                        "max_abs_vs_rounded_cpu": (actual.double() - rounded).abs().max().item(),
                                        "fla_dtype": str(actual.dtype), "finite": bool(torch.isfinite(actual).all())}
        if initial is not None and len(args.lengths) == 1 and args.lengths[0] <= 64 and args.heads == 1:
            vn = result[9].cpu().double()[0, :, 0]
            kg = result[8].cpu().double()[0, :, 0]
            cumulative_last = result[2].cpu().double()[0, -1, 0] * __import__("math").log(2)
            previous = initial[0, 0].double()
            if args.state_v_first:
                previous = previous.T
            rebuilt_state = cumulative_last.exp().unsqueeze(-1) * previous + kg.T @ vn
            final = result[1].cpu().double()[0, 0]
            if args.state_v_first:
                final = final.T
            intermediate_stats["fwd_h_state_identity"] = {
                "max_abs": (final - rebuilt_state).abs().max().item(),
                "meaning": "final state versus exp(FLA Glast)*initial + FLA kg.T @ stored FLA v_new",
                "limitation": "stored v_new is low precision; does not emulate pre-store internal precision"}
    if initial is not None:
        torch.testing.assert_close(initial, initial_before, rtol=0, atol=0)
    import triton
    files = ("fla/ops/gdn2/chunk_fwd.py", "fla/ops/gdn2/chunk_intra.py", "fla/ops/kda/gate.py",
             "fla/ops/gdn2/wy_fast.py", "fla/ops/common/backends/triton_ascend/chunk_delta_h.py")
    report = {
        "fla_commit": "b0de6fc886300ef99b019591cd67abca3f77527b",
        "reference_mode": "original FLA Triton Ascend, separate source tree",
        "source_sha256": {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files},
        "compile_adaptations": adaptations, "torch": torch.__version__, "triton": triton.__version__,
        "shape_b_s_h_k_v": [*shape, args.dim], "seed": 20261117,
        "qkv_dtype": args.qkv_dtype, "lengths": args.lengths, "cu_seqlens": cu,
        "gate_mode": args.gate_mode,
        "state_v_first": args.state_v_first,
        "initial_state_present": initial is not None,
        "reference_initial_state_unchanged": device_initial is None if initial is None else torch.equal(device_initial.cpu(), initial_before),
        "stage_synchronization_for_diagnosis": args.trace_stages,
        "timing_seconds_including_JIT": elapsed, "observations": stats,
        "intermediate_observations": intermediate_stats,
        "status": "executed_not_precision_accepted",
        "scope": "fixed-FLA reference execution; no AscendC DUT, threshold or L1 acceptance",
    }
    (args.output_dir / "reference_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
