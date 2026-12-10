"""F02 omitted logical scale and CPU offsets complete-boundary comparison."""

import argparse
import csv
import hashlib
import inspect
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu
from fla_npu.ops.ascendc import npu_chunk_kda_fwd
from fla_npu.ops.ascendc._stable import _npu_chunk_kda_fwd_native
from fla_npu.ops.ascendc._kda_c64_pad_reuse import eligible
from fla.ops.kda.chunk import chunk_kda
from fla.ops.kda.naive import naive_recurrent_kda
from fla.utils import assert_close
from fla.utils.env import FLA_CI_ENV
from fla.utils.ascend_ub_manager import get_ub_manager


PAIRS = ((60, 60), (64, 64), (100, 100), (64, 32), (128, 128), (256, 256))
PUBLIC_NAMES = ("o", "ht", "gk", "Aqk", "Akk", "w", "u", "qg", "kg",
                "v_new", "h", "initial_state")
SLOT_NAMES = ("q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff")
SLOT_ARGS = ("q_hat_out", "k_hat_out", "q_rstd_out", "k_rstd_out", "beta_eff_out")


def check(label, expected, actual, result):
    if expected is None or actual is None:
        result[label] = {"passed": expected is actual}
        return
    entry = {"expected_shape": list(expected.shape),
             "actual_shape": list(actual.shape),
             "expected_dtype": str(expected.dtype),
             "actual_dtype": str(actual.dtype)}
    if expected.shape == actual.shape:
        entry["max_abs"] = float((expected.float()-actual.float()).abs().max())
    try:
        assert expected.shape == actual.shape and expected.dtype == actual.dtype
        assert_close(label, expected, actual, 0.005)
        entry["passed"] = True
    except (AssertionError, RuntimeError) as exc:
        entry["passed"] = False
        entry["error"] = str(exc)[:600]
    result[label] = entry


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", type=int, required=True)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), required=True)
    p.add_argument("--g-dtype", choices=("fp16", "fp32"), default="fp32")
    p.add_argument("--beta-dtype", choices=("fp16", "fp32"), default="fp32")
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--heads", type=int, required=True)
    p.add_argument("--lengths")
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--mode", choices=("save", "recompute"), default="save")
    p.add_argument("--scale", type=float)
    p.add_argument("--slots", action="store_true")
    p.add_argument("--naive", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--expected-ub-bytes", type=int)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert not FLA_CI_ENV, "precision acceptance requires the original strict assertion branch"
    torch.set_num_threads(1)
    torch.npu.set_device(a.device)
    torch.manual_seed(20261201)
    kd, vd = PAIRS[a.pair]
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
             "fp32": torch.float32}[a.dtype]
    lengths = [int(x) for x in a.lengths.split(",")] if a.lengths else [a.rows]
    assert all(x >= 0 for x in lengths) and sum(lengths) == a.rows
    packed = a.lengths is not None
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    shape = (a.rows, a.heads) if packed else (1, a.rows, a.heads)
    q = torch.randn((*shape, kd), dtype=dtype).npu()
    k = torch.randn_like(q)
    v = torch.randn((*shape, vd), dtype=dtype).npu()
    g = torch.full_like(q, -0.02, dtype=getattr(torch, "float16" if a.g_dtype == "fp16" else "float32"))
    beta = torch.full(shape, 0.25, dtype=getattr(torch, "float16" if a.beta_dtype == "fp16" else "float32"), device=q.device)
    h0 = torch.randn((len(lengths), a.heads, kd, vd),
                     dtype=torch.float32, device=q.device) * 0.05
    scale = kd ** -0.5 if a.scale is None else a.scale
    layout = "TND" if packed else "BSND"
    opts = dict(layout=layout, initial_state=h0, output_final_state=True,
                cu_seqlens=cu if packed else None,
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
                use_exp2=False, disable_recompute=a.mode == "save")
    head_shape = ((a.heads, a.rows) if packed else (1, a.heads, a.rows))

    def slots():
        if not a.slots:
            return {}, {}
        tensors = [torch.full((*head_shape, kd) if i < 2 else head_shape,
                              float("nan"), dtype=torch.float32, device=q.device)
                   for i in range(5)]
        return dict(zip(SLOT_ARGS, tensors)), dict(zip(SLOT_NAMES, tensors))

    def native():
        kw, tensors = slots()
        value = _npu_chunk_kda_fwd_native(q, k, v, g, beta, scale, 64, **opts, **kw)
        return value, tensors

    def padded():
        kw, tensors = slots()
        public_opts = dict(opts)
        if packed:
            public_opts['cu_seqlens'] = torch.tensor(cu, dtype=torch.int64, device=q.device)
            public_opts['cu_seqlens_cpu'] = torch.tensor(cu, dtype=torch.int64)
        value = npu_chunk_kda_fwd(q, k, v, g, beta, chunk_size=64, **public_opts, **kw)
        return value, tensors

    def triton():
        cu_npu = torch.tensor(cu, dtype=torch.long, device=q.device) if packed else None
        cu_cpu = torch.tensor(cu, dtype=torch.long) if packed else None
        return chunk_kda(
            q=q.unsqueeze(0) if packed else q,
            k=k.unsqueeze(0) if packed else k,
            v=v.unsqueeze(0) if packed else v,
            g=g.unsqueeze(0) if packed else g,
            beta=beta.unsqueeze(0) if packed else beta,
            scale=scale, initial_state=h0, output_final_state=True,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
            disable_recompute=a.mode == "save", chunk_size=64,
            cu_seqlens=cu_npu, cu_seqlens_cpu=cu_cpu)

    a.output.mkdir(parents=True, exist_ok=True)
    report = {"pair": [kd, vd], "dtype": a.dtype, "mode": a.mode,
              "g_dtype": a.g_dtype, "beta_dtype": a.beta_dtype,
              "assert_policy": {"FLA_CI_ENV_env": os.getenv("FLA_CI_ENV"), "FLA_CI_ENV_evaluated": bool(FLA_CI_ENV), "ratio": 0.005, "err_atol": 1e-6, "warning": False},
              "input_sha256": {name: hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                               for name, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta), ("h0", h0))},
              "rows": a.rows, "heads": a.heads,
              "lengths": lengths if packed else None, "scale": scale,
              "slots": a.slots, "checks": {}, "eligible": eligible(
                  q, k, v, g, beta, scale, chunk_size=64, **opts),
              "device": torch.npu.get_device_name(a.device),
              "ub_capacity_bytes": get_ub_manager().ub_capacity_bytes,
              "ub_override_bits": os.getenv("ASCEND_UB_CAPACITY_BITS"),
              "triton_source": inspect.getsourcefile(inspect.unwrap(chunk_kda))}
    if a.expected_ub_bytes is not None:
        assert report["ub_capacity_bytes"] == a.expected_ub_bytes, report["ub_capacity_bytes"]
    report["device_occupancy_before"] = subprocess.check_output(["npu-smi", "info"], text=True)
    with torch.no_grad():
        n, nslots = native()
        pval, pslots = padded()
        to, tht, *_ = triton()
        torch.npu.synchronize()
        for label, vals in (("native", n), ("pad", pval)):
            o = vals[0].unsqueeze(0) if packed else vals[0]
            check(label + ".o", to, o, report["checks"])
            check(label + ".ht", tht, vals[1], report["checks"])
        for i, name in enumerate(PUBLIC_NAMES):
            check("cache." + name, n[i], pval[i], report["checks"])
        assert n[-1] is h0 and pval[-1] is h0
        for name in SLOT_NAMES:
            check("slot." + name, nslots.get(name), pslots.get(name), report["checks"])
        if a.naive:
            refs_o, refs_ht = [], []
            for seq, (begin, end) in enumerate(zip(cu[:-1], cu[1:])):
                idx = slice(begin, end)
                qs = q[idx].unsqueeze(0) if packed else q[:, idx]
                ks = k[idx].unsqueeze(0) if packed else k[:, idx]
                vs = v[idx].unsqueeze(0) if packed else v[:, idx]
                gs = g[idx].unsqueeze(0) if packed else g[:, idx]
                bs = beta[idx].unsqueeze(0) if packed else beta[:, idx]
                o, ht = naive_recurrent_kda(
                    q=F.normalize(qs.clone(), p=2, dim=-1),
                    k=F.normalize(ks.clone(), p=2, dim=-1),
                    v=vs.clone(), g=gs.clone(), beta=bs.clone(), scale=scale,
                    initial_state=h0[seq:seq+1].clone(), output_final_state=True)
                refs_o.append(o.squeeze(0) if packed else o)
                refs_ht.append(ht)
            refs_o = torch.cat(refs_o, dim=0 if packed else 1)
            refs_ht = torch.cat(refs_ht, dim=0)
            for label, vals in (("native", n), ("pad", pval)):
                check("naive." + label + ".o", refs_o, vals[0], report["checks"])
                check("naive." + label + ".ht", refs_ht, vals[1], report["checks"])
        report["passed"] = all(v["passed"] for v in report["checks"].values())
        loaded = sorted({line.split()[-1] for line in
                         Path("/proc/self/maps").read_text().splitlines()
                         if ("libcust_opapi.so" in line or "liboptiling.so" in line
                             or "libfla_npu_stable.so" in line)})
        report["loaded_libraries"] = {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in loaded if Path(path).is_file()}
        if a.profile and report["passed"]:
            report["profile"] = {}
            for label, fn in (("native", native), ("pad", padded), ("triton", triton)):
                with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.NPU],
                    schedule=torch_npu.profiler.schedule(wait=0, warmup=0,
                                                         active=1, repeat=1),
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                        str(a.output / ("profile-" + label)))) as prof:
                    fn()
                    torch.npu.synchronize()
                    prof.step()
                tables = list((a.output / ("profile-" + label)).rglob("kernel_details.csv"))
                if len(tables) == 1:
                    rows = list(csv.DictReader(tables[0].open()))
                    report["profile"][label] = {
                        "task_count": len(rows),
                        "tasks": [{key: row.get(key) for key in
                                   ("Name", "Duration(us)", "Block Num")}
                                  for row in rows]}
        if a.bench and report["passed"]:
            funcs = {"native": native, "pad": padded, "triton": triton}
            for _ in range(a.warmup):
                for fn in funcs.values():
                    fn()
            torch.npu.synchronize()
            patterns = (
                (("native", "pad"), ("native", "triton"), ("pad", "triton")),
                (("triton", "pad"), ("triton", "native"), ("pad", "native")),
                (("pad", "native"), ("pad", "triton"), ("native", "triton")),
                (("triton", "native"), ("pad", "native"), ("triton", "pad")),
            )
            samples = []
            for round_id in range(a.rounds):
                order = tuple(label for left, right in patterns[round_id % len(patterns)]
                              for label in (left, right, right, left))
                for pos, label in enumerate(order):
                    torch.npu.synchronize()
                    start = torch.npu.Event(enable_timing=True)
                    end = torch.npu.Event(enable_timing=True)
                    wall_start = time.perf_counter_ns()
                    start.record()
                    funcs[label]()
                    end.record()
                    torch.npu.synchronize()
                    samples.append({"round": round_id, "position": pos,
                                    "route": label,
                                    "device_event_ms": start.elapsed_time(end),
                                    "wall_ms": (time.perf_counter_ns()-wall_start)/1e6})
            with (a.output / "samples.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(samples[0]))
                writer.writeheader()
                writer.writerows(samples)
            report["benchmark"] = {}
            for label in funcs:
                group = [s for s in samples if s["route"] == label]
                report["benchmark"][label] = {}
                for field in ("device_event_ms", "wall_ms"):
                    vals = [s[field] for s in group]
                    report["benchmark"][label][field] = {
                        "min": min(vals), "median": statistics.median(vals),
                        "max": max(vals), "n": len(vals)}
    report["device_occupancy_after"] = subprocess.check_output(["npu-smi", "info"], text=True)
    (a.output / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
