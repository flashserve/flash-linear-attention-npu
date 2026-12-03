"""Check native CP reverse communication using caches from the registered forward."""

import argparse
import runpy
import json
import os
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from time import perf_counter

def full_reference(torch, reference, raw, a_log, bias, d_output, boundaries, rank, tokens, *,
                   local_initial=None, **math):
    """Differentiate a token recurrence with separate parameter leaves for each CP rank."""
    ranks = raw[0].shape[2] // tokens
    leaves = tuple(t.double().requires_grad_() for t in raw)
    alphas = tuple(a_log.double().clone().requires_grad_() for _ in range(ranks))
    biases = None if bias is None else tuple(bias.double().clone().requires_grad_() for _ in alphas)
    start, end = rank * tokens, (rank + 1) * tokens
    expected_h0 = torch.zeros((1, raw[0].shape[1], 128, 128), dtype=torch.float64)
    expected_out = []
    losses = []
    for left, right in zip(boundaries, boundaries[1:]):
        state = None
        cuts = (left, *range((left // tokens + 1) * tokens, right, tokens), right)
        for begin, stop in zip(cuts, cuts[1:]):
            part = begin // tokens
            if begin == start and state is not None:
                expected_h0 = state.detach()
                if local_initial is not None:
                    state = local_initial
            out, state = reference(*(t[:, :, begin:stop] for t in leaves), initial_state=state,
                                   A_log=alphas[part], dt_bias=None if biases is None else biases[part], **math)
            if part == rank:
                expected_out.append(out.detach())
            losses.append((out * d_output[:, begin:stop]).sum())
    parameters = (alphas[rank],) if biases is None else (alphas[rank], biases[rank])
    grads = torch.autograd.grad(sum(losses), (*leaves, *parameters))
    local_grads = (*(value[:, :, start:end] for value in grads[:5]), *grads[5:])
    return local_grads, torch.cat(expected_out, dim=1), expected_h0


def gate_gradient_from_forward_caches(torch, oracle, fwd, raw, a_log, bias, d_output, boundaries,
                                      start, end, **math):
    """Replay the final rank's gate adjoint in FP64, using the device's saved factors."""
    aqk, akk, w, qg, kg, gk, h, v_new = (
        getattr(fwd, name).cpu().double() for name in ("aqk", "akk", "w", "qg", "kg", "gk", "h", "v_new")
    )
    alpha_grad = torch.zeros_like(a_log, dtype=torch.float64)
    local_output_grad = d_output[:, start:end].transpose(1, 2).double()
    chunk_index = 0
    for left, right in zip(boundaries, boundaries[1:]):
        begin, stop = max(left, start), min(right, end)
        if begin >= stop:
            continue
        chunks = list(range(begin, stop, 32))
        adjoint = torch.zeros_like(h[:1])
        for index in range(len(chunks) - 1, -1, -1):
            first, last = chunks[index], min(stop, chunks[index] + 32)
            loc = slice(first - start, last - start)
            state = h[chunk_index + index:chunk_index + index + 1]
            weights = w[:, :, loc]
            correction = v_new[:, :, loc]
            factors = oracle.Chunk32Factors(
                aqk[:, :, loc, :last - first], akk[:, :, loc, :last - first], weights,
                correction + weights @ state, qg[:, :, loc], kg[:, :, loc],
                gk[:, :, last - start - 1].exp(),
            )
            *_, local_alpha, _, adjoint = oracle.chunk32_backward(
                *(x[:, :, first:last] for x in raw), A_log=a_log, dt_bias=bias,
                factors=factors, state=state, dout=local_output_grad[:, :, loc], dstate=adjoint, **math,
            )
            alpha_grad += local_alpha
        chunk_index += len(chunks)
    return alpha_grad


def dump_paired_case(torch, directory, name, fwd, grads, **fixture):
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(**fixture,
             caches={key: value.cpu() for key, value in fwd._asdict().items() if value is not None},
             actual={key: value.cpu() for key, value in grads._asdict().items() if value is not None}),
        directory / name,
    )


def measure_named_backward(torch, dist, args, session, device, rank, world):
    from fla_npu.ops.ascendc import build_flash_kda_cp_context, flash_kda_cp, flash_kda_cp_bwd

    tokens, heads = args.tokens, args.heads
    rng = torch.Generator().manual_seed(4001 + rank)
    shape = (1, heads, tokens, 128)
    qkv = [torch.randn(shape, generator=rng).bfloat16().to(device) for _ in range(3)]
    qkv[0].requires_grad_(True)
    gate = (-8.0 + 0.35 * torch.randn(shape, generator=rng)).to(device)
    beta = torch.randn(shape[:-1], generator=rng).bfloat16().to(device)
    alpha = torch.full((heads,), 0.03, dtype=torch.float32, device=device)
    d_out = (0.25 * torch.randn((1, tokens, heads, 128), generator=rng)).bfloat16().to(device)
    context = build_flash_kda_cp_context([0, tokens * world], session=session)
    opts = dict(cp_context=context, A_log=alpha, layout="BNSD", disable_recompute=not args.recompute)
    stream = torch.npu.current_stream(device)
    begin, middle, end = (torch.npu.Event(enable_timing=True) for _ in range(3))
    samples = []
    cache_bytes = 0
    with torch.enable_grad():
        for index in range(args.measure_iters + 6):
            dist.barrier()
            start = perf_counter()
            begin.record(stream)
            result = flash_kda_cp(*qkv, gate, beta, **opts)
            middle.record(stream)
            caches = {key: value for key, value in result._asdict().items() if key not in ("out", "final_state")}
            grads = flash_kda_cp_bwd(*qkv, gate, beta, d_out, **opts, **caches)
            end.record(stream)
            end.synchronize()
            elapsed_host = 1000 * (perf_counter() - start)
            if index >= 6:
                samples.append([begin.elapsed_time(middle), middle.elapsed_time(end),
                                begin.elapsed_time(end), elapsed_host])
            if index == 0:
                cache_bytes = sum(t.numel() * t.element_size() for t in caches.values() if t is not None)
            del grads, result, caches
    session.check_completion()
    observed = [None] * world
    dist.all_gather_object(observed, (samples, cache_bytes))
    if rank == 0:
        critical = torch.tensor([sample for sample, _ in observed], dtype=torch.float64).amax(dim=0)
        stats = torch.quantile(critical, torch.tensor([0.5, 0.95], dtype=torch.float64), dim=0).T.tolist()
        print("TIMINGS " + json.dumps({
            "cp": world, "heads": heads, "local_tokens": tokens, "recompute": args.recompute,
            "samples": args.measure_iters, "retained_cache_bytes": [cache for _, cache in observed],
            "p50_p95_ms": dict(zip(("forward_stream", "backward_stream", "step_stream", "step_host"), stats)),
        }), flush=True)


def check_named_shmem(torch, dist, args, device, rank, world):
    from fla_npu.ops.ascendc import build_flash_kda_cp_context, create_flash_kda_cp_session, flash_kda_cp

    heads, tokens = args.heads, args.tokens
    total = tokens * world
    start, end = rank * tokens, (rank + 1) * tokens
    batches = ([0, total], list(range(0, total + 1, tokens)),
               [0, tokens + 19, tokens + 37, total], [0, total])
    group = dist.group.WORLD
    rng = torch.Generator().manual_seed(691)
    from types import SimpleNamespace

    oracle_path = Path(__file__).resolve().parents[2] / "tests/atk/chunk_kda_cp_fwd/reference.py"
    oracle = SimpleNamespace(**runpy.run_path(str(oracle_path)))
    with closing(create_flash_kda_cp_session(cp_group=group, num_heads=heads + 1)) as session:
        shmem = session._shmem
        if shmem.exchange_mode != 1 or not shmem.reserve_reverse:
            raise AssertionError("install the scoped named forward and reverse-state OPPs and select AllGather")
        for batch_index, boundaries in enumerate(batches, 1):
            context = build_flash_kda_cp_context(boundaries, session=session)
            math_options = dict(scale=0.071, lower_bound=-2.5) if batch_index == 3 else {}
            saved = []
            for layer in (0, 1):
                shape = (1, heads, total, 128)
                qkv = tuple(torch.randn(shape, generator=rng).bfloat16() for _ in range(3))
                gate = -8.0 + 0.35 * torch.randn(shape, generator=rng)
                beta = torch.randn(shape[:-1], generator=rng)
                gate = gate.bfloat16() if layer == 1 else gate
                beta = beta if layer == 1 else beta.bfloat16()
                a_log = 0.05 * torch.randn(heads, generator=rng)
                raw = (*qkv, gate, beta)
                local = tuple(x[:, :, start:end].contiguous().to(device) for x in raw)
                layout = "BSND" if batch_index == 4 and not args.all_bnsd else "BNSD"
                if args.packed_layouts and batch_index >= 3:
                    layout = "TND" if batch_index == 3 else "NTD"
                if layout in ("BSND", "TND"):
                    local = tuple(t.transpose(1, 2).contiguous() for t in local)
                if layout in ("TND", "NTD"):
                    local = tuple(t.squeeze(0) for t in local)
                    # Verify the operator consumes a view with gaps in its tail axis.
                    spaced = tuple(t.repeat_interleave(2, dim=-1)[..., 1::2] for t in local[:3])
                    local = (*spaced, *local[3:])
                local[0].requires_grad_(True)
                bias = (0.1 * torch.randn((heads, 128), generator=rng)) if batch_index == 3 else None
                dout = (0.25 * torch.randn((1, total, heads, 128), generator=rng)).bfloat16()
                if layer == 1:
                    dout[:, :total - tokens] = 0
                with torch.enable_grad():
                    fwd = flash_kda_cp(*local, A_log=a_log.to(device), layout=layout, disable_recompute=not args.recompute,
                                       dt_bias=None if bias is None else bias.to(device), cp_context=context, **math_options)
                if args.recompute and any(getattr(fwd, name) is not None for name in ("gk", "w", "qg", "kg", "v_new", "h")):
                    raise AssertionError("recompute forward retained an optional cache")
                forward_snapshot = (fwd.H0.cpu(), fwd.out.cpu()) if args.check_forward_integrity else None
                saved.append((layer, fwd, raw, a_log, dout, local, bias, layout, forward_snapshot))
            for layer, fwd, raw, a_log, dout, local, bias, layout, forward_snapshot in reversed(saved):
                d_output = dout[:, start:end].contiguous().to(device)
                if layout in ("TND", "NTD"):
                    d_output = d_output.squeeze(0)
                from fla_npu.ops.ascendc import flash_kda_cp_bwd

                seed = None if layer == 1 and rank != world - 1 else d_output
                grads = flash_kda_cp_bwd(*local, seed, cp_context=context, A_log=a_log.to(device),
                                        dt_bias=None if bias is None else bias.to(device),
                                        layout=layout, disable_recompute=not args.recompute, **math_options,
                                        **{key: value for key, value in fwd._asdict().items()
                                           if key not in ("out", "final_state")})
                error = None
                forward_diagnostics = None
                try:
                    session.check_completion()
                    if rank == world - 1 and args.capture_case == [batch_index, layer]:
                        dump_paired_case(torch, args.failure_dir, f"cp{world}-b{batch_index}-l{layer}-r{rank}.pt",
                                         fwd, grads, raw=raw, a_log=a_log, bias=bias, dout=dout,
                                         boundaries=boundaries, rank=rank, tokens=tokens, math_options=math_options)
                    expected, expected_out, expected_h0 = full_reference(
                        torch, oracle.reference, raw, a_log, bias, dout, boundaries, rank, tokens, **math_options,
                    )
                    forward_diagnostics = (expected_out, expected_h0)
                    expected_names = ("dq", "dk", "dv", "dg", "dbeta", "dA_log", "ddt_bias")
                    if grads._fields != expected_names:
                        raise AssertionError("unexpected public backward result fields")
                    if (grads.ddt_bias is None) != (bias is None):
                        raise AssertionError("dBias optionality does not match the provided bias")
                    if forward_snapshot is not None:
                        saved_h0, saved_out = forward_snapshot
                        actual_h0, actual_out = fwd.H0.cpu(), fwd.out.cpu()
                        torch.testing.assert_close(actual_h0, saved_h0, atol=0, rtol=0, msg="backward changed H0")
                        torch.testing.assert_close(actual_out, saved_out, atol=0, rtol=0, msg="backward changed out")
                        target_out = expected_out.squeeze(0) if layout in ("TND", "NTD") else expected_out
                        torch.testing.assert_close(saved_out.double(), target_out, atol=0.005, rtol=0.005)
                        torch.testing.assert_close(saved_h0.double(), expected_h0, atol=0.02, rtol=0.02)
                        print(f"FORWARD rank={rank} batch={batch_index} layer={layer} "
                              f"H0={(saved_h0.double() - expected_h0).abs().max():.8g} "
                              f"out={(saved_out.double() - target_out).abs().max():.8g}", flush=True)
                    errors = []
                    expected_dtypes = (*(tensor.dtype for tensor in local), torch.float32, torch.float32)
                    for name, actual, target, dtype in zip(expected_names, grads, expected, expected_dtypes):
                        if actual is None:
                            raise AssertionError(f"{name}: missing required gradient")
                        if actual.dtype != dtype or actual.device != device:
                            raise AssertionError(f"{name}: unexpected gradient dtype or device")
                        actual = actual.cpu().double()
                        if name in ("dq", "dk", "dv", "dg", "dbeta"):
                            if layout in ("TND", "NTD"):
                                actual = actual.unsqueeze(0)
                            if layout in ("BSND", "TND"):
                                actual = actual.transpose(1, 2)
                        torch.testing.assert_close(actual, target, atol=0.003, rtol=0.035,
                                                   msg=lambda msg: f"rank {rank} {name}: {msg}")
                        errors.append(float((actual - target).abs().max()))
                except Exception as exc:
                    error = f"rank {rank}, batch {batch_index}, layer {layer}: {exc}"
                    if forward_diagnostics is not None:
                        expected_out, expected_h0 = forward_diagnostics
                        h0_error = (fwd.H0.cpu().double() - expected_h0).abs().max().item()
                        out_error = (fwd.out.cpu().double().reshape_as(expected_out) - expected_out).abs().max().item()
                        error += f"\nForward max abs H0={h0_error:.8g} out={out_error:.8g}"
                    if args.check_forward_integrity and "dA_log:" in str(exc):
                        patched, _, _ = full_reference(
                            torch, oracle.reference, raw, a_log, bias, dout, boundaries, rank, tokens,
                            local_initial=forward_snapshot[0].double(), **math_options,
                        )
                        error += (f"\ndA_log actual={grads.dA_log.cpu().tolist()} "
                                  f"reference={expected[5].tolist()} reference_with_saved_H0={patched[5].tolist()}")
                        if raw[3].dtype == torch.float32:
                            d_gate = grads.dg.cpu().double()
                            if layout in ("TND", "NTD"):
                                d_gate = d_gate.unsqueeze(0)
                            if layout in ("BSND", "TND"):
                                d_gate = d_gate.transpose(1, 2)
                            biased_gate = raw[3][:, :, start:end].double()
                            if bias is not None:
                                biased_gate = biased_gate + bias[None, :, None, :]
                            reduced = (d_gate * biased_gate).sum(dim=(0, 2, 3))
                            error += f"\ndA_log reduced_from_actual_dg={reduced.tolist()}"
                        if rank == world - 1 and not args.recompute:
                            cached_grad = gate_gradient_from_forward_caches(
                                torch, oracle, fwd, raw, a_log, bias, dout, boundaries, start, end, **math_options,
                            )
                            error += f"\ndA_log fp64_backward_from_forward_caches={cached_grad.tolist()}"
                            if args.failure_dir:
                                case = f"cp{world}-b{batch_index}-l{layer}-r{rank}-dalpha.pt"
                                dump_paired_case(torch, args.failure_dir, case, fwd, grads, raw=raw, a_log=a_log,
                                                 bias=bias, dout=dout, boundaries=boundaries, rank=rank,
                                                 tokens=tokens, math_options=math_options)
                failures = [None] * world
                dist.all_gather_object(failures, error, group=group)
                if any(failures):
                    raise AssertionError(" | ".join(failure for failure in failures if failure))
                print(f"rank={rank} batch={batch_index} layer={layer} recompute={args.recompute} "
                      f"gradients_max_abs={errors} PASS",
                      flush=True)
        if args.measure_iters:
            del saved, fwd, grads
            measure_named_backward(torch, dist, args, session, device, rank, world)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, required=True)
    parser.add_argument("--heads", type=int, default=19)
    parser.add_argument("--tokens", type=int, default=133)
    cache_policy = parser.add_mutually_exclusive_group()
    cache_policy.add_argument("--full-cache", action="store_true", help="check paired named backward with full caches")
    cache_policy.add_argument("--recompute", action="store_true", help="check paired named backward with reduced caches")
    parser.add_argument("--measure-iters", type=int, default=0, help="time the paired operator after accuracy checks")
    parser.add_argument("--check-forward-integrity", action="store_true",
                        help="snapshot H0 and output before backward to diagnose paired accuracy failures")
    parser.add_argument("--all-bnsd", action="store_true", help="keep final batch BNSD to isolate layout effects")
    parser.add_argument("--packed-layouts", action="store_true",
                        help="exercise strided TND and NTD Q/K/V in the last two training batches")
    parser.add_argument("--failure-dir", type=Path, help="save tensors for a final-rank full-cache dA_log failure")
    parser.add_argument("--capture-case", type=int, nargs=2, metavar=("BATCH", "LAYER"),
                        help="also save the final rank's tensors for a selected training case")
    args = parser.parse_args()
    if args.capture_case is not None and (args.failure_dir is None or args.capture_case[0] not in range(1, 5)
                                          or args.capture_case[1] not in range(2)):
        parser.error("--capture-case requires --failure-dir, a batch in [1,4] and a layer in [0,1]")
    if args.packed_layouts and (args.all_bnsd or not args.check_forward_integrity):
        parser.error("--packed-layouts requires a paired integrity check and excludes --all-bnsd")
    if args.failure_dir and not (args.check_forward_integrity and not args.recompute):
        parser.error("--failure-dir requires --check-forward-integrity and --full-cache")
    if not 1 <= args.heads <= 128 or args.tokens <= 37:
        parser.error("require 1–128 heads and more than 37 tokens per rank")
    if args.measure_iters < 0:
        parser.error("--measure-iters must be nonnegative")

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    if len(args.devices) != world or world < 2:
        parser.error("require one device per participating rank")
    device = torch.device("npu", args.devices[rank])
    torch.npu.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        check_named_shmem(torch, dist, args, device, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
