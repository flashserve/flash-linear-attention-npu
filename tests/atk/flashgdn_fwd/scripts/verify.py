# SPDX-License-Identifier: BSD-3-Clause
"""Development checks for the installed FlashGdnFwd; no ATK dependency."""

import argparse
import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

from flashgdn_cases import CASES, PERF_CASES, Case, make_inputs, step2_views
from flashgdn_reference import SLOTS, flashgdn_cpu


# The packed tail schedules a short and a long solve on the same AIV. These
# extra developer cases do not change the frozen ATK candidate list.
REUSE_CASES = {
    "reuse128": Case(257, "NTD", hv=9, cu=(0, 0, 3, 257), chunk=128, norm=True, gate=True,
                     sigmoid=True, save=True, v_first=True, output_final_state=False),
    "reuse64": Case(259, "BSND", batch=2, hk=2, hv=10, chunk=64, save=True, states=True),
    "reuse32": Case(131, "TND", hv=16, cu=(0, 1, 34, 131), chunk=32, norm=True, save=True),
    # More than 40 independent chains so a 910B3 AIV must reuse both state slots.
    "state_fp32_vk": Case(65, "BSND", batch=3, hk=4, hv=16, initial="fp32", v_first=True,
                          states=True, norm=True, gate=True, sigmoid=True, save=True),
    "state_bf16_vk": Case(67, "NTD", hk=4, hv=16, cu=(0, 0, 3, 4, 20, 20, 67), chunk=64,
                          initial="bf16", v_first=True, states=True, save=True, norm=True),
    "state_bf16_kv": Case(69, "TND", hk=4, hv=16, cu=(0, 3, 3, 31, 34, 69),
                          initial="bf16", states=True, save=True, gate=True, sigmoid=True),
    "state_zero_vk": Case(71, "BNSD", batch=3, hk=4, hv=16, v_first=True, states=True),
    "state_seed": Case(33, "BSND", batch=3, hk=4, hv=16, initial="fp32"),
    # T=1 takes the BHT gate path immediately after the VK seed transpose.
    "state_gate_index": Case(1, "BSND", hv=9, initial="bf16", v_first=True, sigmoid=True,
                             save=True, output_final_state=False),
}

# (atol, rtol), applied to every element. No mismatch-rate allowance.
TOLERANCE = {
    "o": (5e-4, 0.02), "ht": (0.003, 0.02), "h": (0.003, 0.02), "A": (0.001, 0.02),
    "q_hat": (5e-4, 0.01), "k_hat": (5e-4, 0.01), "q_rstd": (2e-5, 2e-5),
    "k_rstd": (2e-5, 2e-5), "g_cumsum": (2e-5, 2e-5), "beta_eff": (2e-5, 2e-5),
}


def same_bytes(x, y):
    if x is None or y is None:
        return x is y
    return (x.dtype == y.dtype and x.shape == y.shape and
            torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))


def compare(name, actual, expected, case):
    if actual is None or expected is None:
        return {"ok": actual is expected, "none": actual is None, "expected_none": expected is None}
    result = {"shape": list(actual.shape), "dtype": str(actual.dtype), "ok": False}
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(result, expected_shape=list(expected.shape), expected_dtype=str(expected.dtype))
    atol, rtol = TOLERANCE[name]
    x, y = actual.double(), expected.double()
    err = (x - y).abs()
    finite = torch.isfinite(x) & torch.isfinite(y)
    bad = ~finite | (err > atol + rtol * y.abs())
    if name == "A":
        # The unit diagonal, upper triangle and all unused tail columns are exact.
        cu = case.cu or (0, case.tokens)
        rows = torch.cat([torch.arange(end - start) % case.chunk for start, end in zip(cu, cu[1:])])
        exact = torch.arange(case.chunk)[None, :] >= rows[:, None]
        bad |= exact & (x != y)
    if name in ("q_hat", "k_hat") and not case.norm:
        bad |= x != y
    if name == "ht" and case.cu:
        for i, (start, end) in enumerate(zip(case.cu, case.cu[1:])):
            if start == end:
                bad[i] |= x[i] != y[i]
    count = int(bad.sum())
    result.update(ok=count == 0, mismatches=count, elements=x.numel(), nonfinite=int((~finite).sum()),
                  max_abs=float(err.max()) if x.numel() and finite.all() else None)
    if count:
        index = tuple(bad.nonzero()[0].tolist())
        result.update(first_index=index, actual=str(x[index].item()), expected=str(y[index].item()))
    return result


def verify(dut, inputs, expected, case, repeat):
    slots = {}
    first = {}
    for i in range(repeat):
        outputs = dut(**inputs)
        torch.npu.synchronize()
        if not isinstance(outputs, tuple) or len(outputs) != len(expected):
            raise ValueError(f"expected {len(expected)}-tuple; got {type(outputs)} length {len(outputs)}")
        for name, value, ref in zip(SLOTS, outputs, expected):
            if value is not None and (not isinstance(value, torch.Tensor) or value.device != inputs['q'].device):
                raise TypeError(f"{name}: expected an NPU tensor on the input device")
            host = None if value is None else value.detach().cpu()
            if not i:
                first[name] = host
                slots[name] = compare(name, host, ref, case)
                slots[name]["different_repeats"] = []
            elif not same_bytes(first[name], host):
                slots[name]["different_repeats"].append(i + 1)
                slots[name]["ok"] = False
            if name in ("q_hat", "k_hat") and case.save and not case.norm:
                if value is None or value.data_ptr() != inputs[name[0]].data_ptr():
                    slots[name].update(ok=False, alias_missing=True)
    return {"ok": all(item["ok"] for item in slots.values()), "slots": slots}


def route(dut, inputs, warmup, repeat):
    """No oracle, D2H, comparison, or tensor processing in the timed region."""
    for _ in range(warmup):
        dut(**inputs)
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeat):
        result = dut(**inputs)
    torch.npu.synchronize()
    elapsed = time.perf_counter_ns() - start
    return {"ok": True, "calls": repeat, "wall_us_per_call": elapsed / repeat / 1000,
            "outputs": [list(x.shape) if x is not None else None for x in result]}


def run_case(dut, case, seed, args):
    values = make_inputs(case, seed)
    if case == REUSE_CASES["reuse128"]:
        values["a_log"] = values["a_log"].half()
        values["dt_bias"] = values["dt_bias"].half()
    inputs = {k: v.to(f"npu:{args.device}") if isinstance(v, torch.Tensor) else v for k, v in values.items()}
    if case.step2:
        inputs = step2_views(inputs)
    if args.mode == "route":
        result = route(dut, inputs, args.warmup, args.repeat)
    else:
        result = verify(dut, inputs, flashgdn_cpu(**values), case, args.repeat)
    result["strides"] = {k: inputs[k].stride() for k in ("q", "k", "v")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mode", choices=("verify", "route"), default="verify")
    parser.add_argument("--case", action="append", choices=[*CASES, *PERF_CASES, *REUSE_CASES])
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--repeat", type=int, default=2, help="total calls per case, including the first")
    parser.add_argument("--warmup", type=int, default=0, help="extra calls before timing in route mode")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    names = args.case or list(CASES)
    if args.repeat < (2 if args.mode == "verify" else 1) or args.warmup < 0:
        parser.error("repeat must be >=2 for verify or >=1 for route, warmup must be >=0")
    if args.mode == "verify" and (args.warmup or set(names).intersection(PERF_CASES)):
        parser.error("performance cases and --warmup require --mode route")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    report = dict(mode=args.mode, device=args.device, torch=torch.__version__, repeat=args.repeat,
                  warmup=args.warmup, cases=[], ok=False, planned=names, seeds=args.seed or [1462])
    if args.mode == "verify":
        report["atol_rtol"] = TOLERANCE

    def save():
        args.json.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")

    try:
        import torch_npu
        from fla_npu.ops import ascendc

        torch.set_num_threads(1)
        torch.npu.set_device(args.device)
        report.update(torch_npu=torch_npu.__version__, ascendc=ascendc.__file__,
                      soc=torch.npu.get_device_name(args.device))
        save()
        for name in names:
            case = (CASES | PERF_CASES | REUSE_CASES)[name]
            for seed in report["seeds"]:
                record = dict(name=name, seed=seed, spec=asdict(case), ok=False)
                report["cases"].append(record)
                try:
                    record.update(run_case(ascendc.npu_flashgdn_fwd, case, seed, args))
                except Exception:
                    record["error"] = traceback.format_exc()
                print(json.dumps(record, allow_nan=False), flush=True)
                save()
        report["ok"] = all(item["ok"] for item in report["cases"])
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        save()
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
