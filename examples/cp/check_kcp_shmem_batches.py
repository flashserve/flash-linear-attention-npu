# SPDX-License-Identifier: BSD-3-Clause
"""Compare the registered SHMEM forward across batches to the CPU FP64 recurrence."""

import argparse
import ctypes
from datetime import timedelta
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import (
    build_flash_kda_cp_context,
    create_flash_kda_cp_session,
    flash_kda_cp,
)


def copy_device_bytes(destination, address, size):
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    copy.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    copy.restype = ctypes.c_int
    rc = copy(destination, size, address, size, 2)
    if rc:
        raise AssertionError(f"reading the internal SHMEM window failed: {rc}")


def read_gather_h0(context, descriptor, heads):
    """Read the first-segment initial state after the private window has drained."""
    base = descriptor[2] & ((1 << 64) - 1)
    slots = (context.world_size - 1).bit_length() + 1 if descriptor[0] == 2 else context.world_size
    address = base + slots * context.num_heads * 2 * 128 * 128 * 4
    state = torch.empty((1, heads, 128, 128), dtype=torch.float32, device="cpu")
    copy_device_bytes(state.data_ptr(), address, state.numel() * state.element_size())
    return state


def check_source_slots(descriptor, batch, epoch):
    rank, world = descriptor[1], len(descriptor) - 5
    # The source-indexed window ends with READY, FREE, two staging lines
    # and three local completion lines. Check after every rank has drained.
    words_per_line = 8
    base = descriptor[2] & ((1 << 64) - 1)
    start = base + descriptor[3] - (2 * world + 5) * 32
    flags = (ctypes.c_uint32 * (2 * world * words_per_line))()
    copy_device_bytes(ctypes.addressof(flags), start, ctypes.sizeof(flags))
    first = rank - batch.metadata.pre_num_ranks
    for source in range(world):
        line = source * words_per_line
        required = batch.exchange_mode != 0 and first <= source < rank
        expected_ready = required if descriptor[0] == 3 else batch.exchange_mode != 0 and source != rank
        if (flags[line] == epoch) != expected_ready:
            raise AssertionError(f"epoch {epoch}, source {source}: unexpected READY {flags[line]}")
        if expected_ready and flags[line + 1] != required:
            raise AssertionError(f"epoch {epoch}, source {source}: unexpected payload flag {flags[line + 1]}")
        if flags[(world + source) * words_per_line] != 1:
            raise AssertionError(f"epoch {epoch}, peer {source}: slot credit was not returned")


def read_farthest_scan_slot_e(context, descriptor, heads):
    farthest_slot = (context.world_size - 1).bit_length() - 1
    base = descriptor[2] & ((1 << 64) - 1)
    # Each head stores [E | M] with both matrices packed side by side per row.
    payload = torch.empty((heads, 128, 2 * 128), dtype=torch.float32, device="cpu")
    head_bytes = payload[0].numel() * payload.element_size()
    address = base + farthest_slot * context.num_heads * head_bytes
    copy_device_bytes(payload.data_ptr(), address, heads * head_bytes)
    return payload[:, :, :128].unsqueeze(0)


def compact_scan_batches(world):
    tokens = 65
    total = tokens * world
    farthest = 1 << ((world - 1).bit_length() - 1)
    return [
        (tokens, (0, 17, total)),  # Rank 0 has two local segments and sends its tail.
        (tokens, tuple(range(0, total + 1, tokens))),
        (tokens, (0, farthest * tokens + 17, total)),  # Only 0 -> farthest uses the farthest slot.
        (tokens, (0, tokens, (farthest + 1) * tokens + 17, total)),  # Move that edge to 1 -> farthest + 1.
        (33, (0, 33 * world)),  # All farthest edges, with a one-token tail in each shard.
    ]


def read_gather_completion(descriptor):
    address = (descriptor[2] & ((1 << 64) - 1)) + descriptor[3] - 3 * 32
    flags = (ctypes.c_uint32 * 24)()
    copy_device_bytes(ctypes.addressof(flags), address, ctypes.sizeof(flags))
    return f"received={flags[0]} sent={flags[8]} completed={flags[16]}"

def layout_inputs(tensors, layout):
    if layout == "BNSD":
        return tensors
    if layout == "BSND":
        return tuple(tensor.transpose(1, 2).contiguous() for tensor in tensors)
    if layout == "TND":
        tensors = tuple(tensor.squeeze(0).transpose(0, 1).contiguous() for tensor in tensors)
    else:
        tensors = tuple(tensor.squeeze(0) for tensor in tensors)
    result = []
    for tensor, step, offset in zip(tensors[:3], (2, 3, 5), (1, 2, 3)):
        storage = tensor.new_empty((*tensor.shape[:-1], tensor.size(-1) * step + offset))
        strided = storage[..., offset::step]
        strided.copy_(tensor)
        result.append(strided)
    return (*result, *tensors[3:])


def check_training_caches(rank, layout, cases, oracle, owner, state_v_first, safe_gate):
    for index, (work, raw_inputs) in enumerate(cases):
        epoch, batch, local, alpha, expected, expected_h0 = work
        expected_out, expected_state = expected[:2]
        inputs = layout_inputs(local, layout)
        inputs[0].requires_grad_(True)
        options = dict(A_log=alpha, cp_context=batch, output_final_state=True, layout=layout,
                       state_v_first=state_v_first, safe_gate=safe_gate, lower_bound=-5.0,
                       use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
        if index == 0:
            try:
                flash_kda_cp(*inputs, **options, disable_recompute=rank != 0)
            except ValueError as exc:
                if "CP ranks disagree" not in str(exc):
                    raise
            else:
                raise AssertionError("expected collective rejection of mixed save policies")
        with torch.enable_grad():
            small = flash_kda_cp(*inputs, **options)
            full = flash_kda_cp(*inputs, **options, disable_recompute=True)
        owner.check_completion()
        error = None
        try:
            if any(cache is None for cache in (*small[2:5], *small[11:], *full[2:])):
                raise AssertionError("a required training cache was omitted")
            if any(cache is not None for cache in small[5:11]):
                raise AssertionError("recompute mode allocated one of its six omitted caches")
            full = type(full)(*(tensor.cpu() for tensor in full))
            for a, b in zip((*small[:5], *small[11:]), (*full[:5], *full[11:])):
                torch.testing.assert_close(a.cpu(), b, atol=0, rtol=0)
            for state in (full.H0, full.h, full.final_state):
                if not state.is_contiguous():
                    raise AssertionError("public states must use contiguous storage")
            if state_v_first:
                full = full._replace(H0=full.H0.transpose(-1, -2), h=full.h.transpose(-1, -2),
                                     final_state=full.final_state.transpose(-1, -2))
            heads, tokens = local[0].shape[1:3]
            vector = (1, heads, tokens, 128)
            matrix = (1, heads, tokens, 32)
            scalar = (1, heads, tokens)
            shapes = ((1, heads, 128, 128), matrix, matrix, vector, vector, vector, vector, vector,
                      (batch.metadata.num_chunks, heads, 128, 128), vector, vector, scalar, scalar, scalar)
            for name, tensor, shape in zip(full._fields[2:], full[2:], shapes):
                dtype = torch.float32 if name in ("H0", "gk", "q_rstd", "k_rstd", "beta_eff") else torch.bfloat16
                if tensor.shape != shape or tensor.dtype != dtype:
                    raise AssertionError(f"{name} has shape {tensor.shape} and dtype {tensor.dtype}")
            out = full.out.unsqueeze(0) if layout in ("TND", "NTD") else full.out
            torch.testing.assert_close(out.double(), expected_out, atol=0.005, rtol=0.005)
            torch.testing.assert_close(full.final_state.double(), expected_state, atol=0.02, rtol=0.02)
            if batch.metadata.pre_num_ranks:
                torch.testing.assert_close(full.H0.double(), expected_h0, atol=0.02, rtol=0.02)
            else:
                torch.testing.assert_close(full.H0, torch.zeros_like(full.H0), atol=0, rtol=0)
            start, end = rank * tokens, (rank + 1) * tokens
            boundaries = batch.metadata.global_cu_seqlens
            a_log = alpha.cpu()
            oracle.check_saved_matrices(oracle, raw_inputs, a_log, boundaries, start, end, full.aqk, full.akk)
            prepare = dict(q_hat=full.q_hat, k_hat=full.k_hat, q_rstd=full.q_rstd, k_rstd=full.k_rstd,
                           beta_eff=full.beta_eff)
            oracle.check_saved_prepare(tuple(tensor[:, :, start:end] for tensor in raw_inputs), prepare)
            oracle.check_saved_activations(oracle, raw_inputs, a_log, boundaries, start, end,
                                    dict(gk=full.gk, qg=full.qg, kg=full.kg))
            oracle.check_saved_states(oracle, raw_inputs, a_log, boundaries, start, end, full.h, full.v_new,
                               full.H0, full.aqk, full.qg, out.double())
            oracle.check_saved_w(oracle, raw_inputs, a_log, boundaries, start, end, full.w, full.akk,
                          full.k_hat, full.gk, full.beta_eff)
        except Exception as exc:
            error = f"rank {rank} epoch {epoch}: {exc}"
        failures = [None] * dist.get_world_size()
        dist.all_gather_object(failures, error)
        if any(failures):
            raise AssertionError(" | ".join(failure for failure in failures if failure))
        print(f"rank={rank} epoch={epoch} both training save policies PASS", flush=True)


def run(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 2 or len(args.devices) != world:
        raise ValueError("Pass one device per rank and use at least two ranks")
    device = torch.device("npu", args.devices[rank])
    torch.npu.set_device(device)
    oracle = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/atk/flash_kda_cp_fwd/reference.py"))
    reference = oracle["packed_shard_reference"]
    context = create_flash_kda_cp_session(cp_group=dist.group.WORLD, num_heads=args.heads + 1)
    try:
        descriptor = context._shmem.host.read_context(context._shmem.handle, world)
        if (len(descriptor) != 5 + world or descriptor[0] != context._shmem.exchange_mode
                or descriptor[0] not in (1, 2, 3, 4) or descriptor[1] != rank):
            raise AssertionError("expected the named forward arena descriptor")
        batches = [
            (65, (0, 65 * world)),
            (65, tuple(range(0, 65 * (world + 1), 65))),
            (97, (0, 19, 97 * world)),
        ]
        if world == 3:
            batches.extend([(65, (0, 130, 195)), (65, (0, 65, 195)), (65, (0, 130, 195))])
        if world >= 4:
            batches.append((128, (0, 160, 192, 128 * world)))
            end = 65 * world
            batches.extend([(65, (0, 130, end)), (65, (0, 65, 195, end)), (65, (0, 130, end))])
        if descriptor[0] in (3, 4) and world >= 3:
            # Skip the 0 -> 1 slot for two epochs, then use it again.
            t = 65
            rank_cuts = tuple(range(0, t * (world + 1), t))
            first_edge = (0, *rank_cuts[2:])
            next_edge = (*rank_cuts[:2], *rank_cuts[3:])
            batches.extend((t, cuts) for cuts in (first_edge, rank_cuts, next_edge, first_edge))
        if args.boundary_sweep:
            batches.extend((tokens, (0, tokens * world)) for tokens in (31, 32, 33, 64, 127, 128, 129))
        batches.append((65, (0, 65 * world)))
        if args.compact_scan_coverage:
            if world not in (4, 8) or descriptor[0] != 2:
                raise ValueError("compact scan coverage requires named ptp_scan_em with CP4 or CP8")
            batches = compact_scan_batches(world)
        work, training = [], []
        use_qk_norm = not args.pre_normalized_qk
        use_beta_sigmoid = not args.pre_activated_beta
        activation = dict(use_qk_l2norm_in_kernel=use_qk_norm, use_beta_sigmoid_in_kernel=use_beta_sigmoid)
        expected_slot_e = None
        for epoch, (tokens, boundaries) in enumerate(batches, 1):
            if epoch == 1:
                device_boundaries = torch.tensor(boundaries, dtype=torch.int32, device=device)
                invalid_mirror = (*boundaries[:-1], boundaries[-1] - 1, boundaries[-1]) if rank == 0 else boundaries
                try:
                    build_flash_kda_cp_context(device_boundaries, session=context, cu_seqlens_cpu=invalid_mirror)
                except ValueError as exc:
                    if "rank 0: cu_seqlens_cpu must have the same length" not in str(exc):
                        raise
                else:
                    raise AssertionError("all ranks should reject rank 0's mismatched CPU mirror")
                batch = build_flash_kda_cp_context(device_boundaries, session=context, cu_seqlens_cpu=boundaries)
                if batch.batch_id != 1:
                    raise AssertionError("a rejected batch must not advance the batch ID")
                print(f"rank={rank} collective CPU mirror check complete", flush=True)
            else:
                batch = build_flash_kda_cp_context(boundaries, session=context)
            rng = torch.Generator().manual_seed(912 + epoch)
            shape = (1, args.heads, tokens * world, 128)
            qkv = [torch.randn(shape, generator=rng).bfloat16() for _ in range(3)]
            gate = 0.35 * torch.randn(shape, generator=rng) - 6.0
            beta = torch.randn(shape[:-1], generator=rng)
            if not args.fp32_gate_beta:
                if epoch % 4 in (2, 3):
                    gate = gate.bfloat16()
                if epoch % 4 in (0, 3):
                    beta = beta.bfloat16()
            alpha = 0.1 * torch.randn(args.heads, generator=rng)
            use_gate = args.forward_mode != "precomputed"
            safe_gate = args.forward_mode in ("bounded", "no-alpha")
            lower_bound = None if args.forward_mode == "softplus" else args.lower_bound
            if args.forward_mode == "no-alpha" or not use_gate:
                alpha = None
            if args.forward_mode in ("softplus", "precomputed"):
                gate = gate.float()
                gate[:, :, ::7] = 110.0 if use_gate else -110.0
            if args.pre_normalized_qk:
                # Use different non-unit norms to detect accidental normalization.
                for i, target_norm in enumerate((1.25, 0.75)):
                    features = qkv[i].float()
                    qkv[i] = (features * (target_norm * torch.rsqrt(
                        features.square().sum(-1, keepdim=True) + 1e-6))).to(qkv[i].dtype)
            if args.pre_activated_beta:
                beta = beta.float().sigmoid().to(beta.dtype)
            start, end = rank * tokens, (rank + 1) * tokens
            expected = reference(*qkv, gate, beta, A_log=alpha, cu_seqlens=boundaries, start=start, end=end,
                                 scale=args.scale, lower_bound=lower_bound, use_gate_in_kernel=use_gate,
                                 return_h=args.return_intermediate_states, **activation)
            if args.check_scan_slot and epoch == len(batches) and rank >= world // 2:
                # Only inspect the last batch so the preceding calls can stay queued.
                source_end = (rank - world // 2 + 1) * tokens
                prefix = [tensor[:, :, :source_end] for tensor in (*qkv, gate, beta)]
                _, expected_slot_e = oracle["reference"](*prefix, A_log=alpha, lower_bound=args.lower_bound)
            local = tuple(tensor[:, :, start:end].contiguous().to(device) for tensor in (*qkv, gate, beta))
            h0 = None
            if args.check_h0:
                first = max(cut for cut in boundaries if cut <= start)
                h0 = torch.zeros((1, args.heads, 128, 128), dtype=torch.float64)
                if first < start:
                    prefix = [tensor[:, :, first:start] for tensor in (*qkv, gate, beta)]
                    _, h0 = oracle["reference"](*prefix, A_log=alpha, lower_bound=args.lower_bound, **activation)
            work.append((epoch, batch, local, None if alpha is None else alpha.to(device), expected, h0))
            if args.check_training_caches and (epoch <= 3 or epoch == 4 and world >= 4):
                training.append((work[-1], (*qkv, gate, beta)))

        with torch.inference_mode():
            results = []
            _, _, tensors, alpha, _, _ = work[0]
            mismatched_batch = work[1 if rank == 0 else 0][1]
            try:
                flash_kda_cp(*layout_inputs(tensors, args.gather_layout), A_log=alpha,
                             cp_context=mismatched_batch, layout=args.gather_layout)
            except ValueError as exc:
                if "preflight failed" not in str(exc):
                    raise
            else:
                raise AssertionError("all ranks should reject a mismatched context before launch")
            try:
                flash_kda_cp(*layout_inputs(tensors, args.gather_layout), A_log=alpha,
                             cp_context=work[0][1], layout=args.gather_layout,
                             state_v_first=rank != 0)
            except ValueError as exc:
                if "CP ranks disagree" not in str(exc):
                    raise
            else:
                raise AssertionError("all ranks should reject a mismatched state layout")
            for key in ("use_qk_l2norm_in_kernel", "use_beta_sigmoid_in_kernel"):
                try:
                    flash_kda_cp(*layout_inputs(tensors, args.gather_layout), cp_context=work[0][1],
                                 layout=args.gather_layout, **{key: rank != 0})
                except ValueError as exc:
                    if "CP ranks disagree" not in str(exc):
                        raise
                else:
                    raise AssertionError(f"all ranks should reject a mismatched {key}")
            delayed_rank = world // 2 if args.compact_scan_coverage else 1
            if args.delay_consumer and rank == delayed_rank:
                # Add queued work on the same stream so rank 0 can submit later
                # generations while rank 1 has yet to consume the first slot.
                workload = torch.zeros((2048, 2048), dtype=torch.bfloat16, device=device)
                scratch = torch.empty_like(workload)
                for _ in range(24):
                    torch.mm(workload, workload, out=scratch)
            for epoch, batch, local, alpha, _, h0 in work:
                inputs = layout_inputs(local, args.gather_layout)
                kwargs = {} if args.gather_layout == "BSND" else {"layout": args.gather_layout}
                saved_h0 = None
                failure = None
                try:
                    if use_qk_norm or use_beta_sigmoid or use_gate:
                        kwargs.update(activation, A_log=alpha, lower_bound=lower_bound,
                                      safe_gate=safe_gate, use_gate_in_kernel=use_gate)
                    fwd = flash_kda_cp(*inputs, cp_context=batch, output_final_state=True, scale=args.scale,
                                       state_v_first=args.state_v_first,
                                       return_intermediate_states=args.return_intermediate_states, **kwargs)
                    out, state = fwd.out, fwd.final_state
                    if len(fwd) != 16 or any(cache is not None for cache in (*fwd[2:10], *fwd[11:])):
                        raise AssertionError("inference may only return the requested diagnostic state in the cache fields")
                    if (fwd.h is not None) != args.return_intermediate_states:
                        raise AssertionError("h must follow return_intermediate_states")
                    if not state.is_contiguous() or fwd.h is not None and not fwd.h.is_contiguous():
                        raise AssertionError("public states must use contiguous storage")
                    if args.check_h0:
                        context.check_completion()
                        if batch.metadata.pre_num_ranks:
                            saved_h0 = read_gather_h0(context, descriptor, args.heads)
                except Exception as exc:
                    if not args.check_h0:
                        raise
                    failure = f"rank {rank} epoch {epoch}: {exc}"
                    try:
                        failure += f" ({read_gather_completion(descriptor)})"
                    except Exception:
                        pass
                if args.check_h0:
                    # Diagnostics drain the device and can fail on only one
                    # rank. Report it before the next forward collective.
                    failures = [None] * world
                    with torch.inference_mode(False):
                        dist.all_gather_object(failures, failure)
                    if any(failures):
                        raise RuntimeError(" | ".join(reason for reason in failures if reason))
                    if descriptor[0] in (3, 4):
                        failure = None
                        try:
                            check_source_slots(descriptor, batch, epoch)
                        except Exception as exc:
                            failure = f"rank {rank}: {exc}"
                        with torch.inference_mode(False):
                            dist.all_gather_object(failures, failure)
                        if any(failures):
                            raise AssertionError(" | ".join(reason for reason in failures if reason))
                if args.gather_layout in ("TND", "NTD"):
                    out = out.unsqueeze(0)
                results.append((out, state, saved_h0, fwd.h))
        context.check_completion()
        if expected_slot_e is not None:
            slot_e = read_farthest_scan_slot_e(context, descriptor, args.heads).double()
            torch.testing.assert_close(slot_e, expected_slot_e, atol=0.02, rtol=0.02)
            print(f"rank={rank} farthest scan slot E_max_abs={(slot_e - expected_slot_e).abs().max().item():.6f} PASS",
                  flush=True)
        if args.check_training_caches:
            check_training_caches(rank, args.gather_layout, training, SimpleNamespace(**oracle), context,
                                  args.state_v_first, safe_gate)
        for (epoch, batch, _, _, expected, expected_h0), (out, state, saved_h0, h) in zip(work, results):
            expected_out, expected_state = expected[:2]
            if args.state_v_first:
                expected_state = expected_state.transpose(-1, -2)
            out, state = out.cpu().double(), state.cpu().double()
            h_error = ""
            if h is not None:
                expected_h = expected[2].transpose(-1, -2) if args.state_v_first else expected[2]
                h = h.cpu().double()
                torch.testing.assert_close(h, expected_h, atol=0.02, rtol=0.02)
                h_error = f" h_max_abs={(h - expected_h).abs().max().item():.6f}"
            torch.testing.assert_close(out, expected_out, atol=0.005, rtol=0.005)
            torch.testing.assert_close(state, expected_state, atol=0.02, rtol=0.02)
            if saved_h0 is not None:
                torch.testing.assert_close(saved_h0.cpu().double(), expected_h0, atol=0.02, rtol=0.02)
            print(f"rank={rank} epoch={epoch} offsets={batch.cu_seqlens} "
                  f"pre={batch.metadata.pre_num_ranks} post={batch.metadata.post_num_ranks} "
                  f"out_max_abs={(out - expected_out).abs().max().item():.6f} "
                  f"state_max_abs={(state - expected_state).abs().max().item():.6f}{h_error} PASS", flush=True)
    finally:
        context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", type=int, nargs="+")
    parser.add_argument("--heads", type=int, default=17)
    parser.add_argument("--boundary-sweep", action="store_true", help="also check chunk and 128-token window edges")
    parser.add_argument("--compact-scan-coverage", action="store_true", help="check five batches that reuse the farthest scan slot")
    parser.add_argument("--check-scan-slot", action="store_true", help="also compare E from the farthest scan slot to FP64")
    parser.add_argument("--fp32-gate-beta", action="store_true", help="use FP32 gate and beta for all batches")
    parser.add_argument("--gather-layout", choices=("BNSD", "BSND", "TND", "NTD"), default="BNSD")
    parser.add_argument("--check-h0", action="store_true")
    parser.add_argument("--check-training-caches", action="store_true")
    parser.add_argument("--delay-consumer", action="store_true", help="queue extra device work on a receiving rank")
    parser.add_argument("--scale", type=float)
    parser.add_argument("--lower-bound", type=float, default=-5.0)
    parser.add_argument("--forward-mode", choices=("bounded", "no-alpha", "softplus", "precomputed", "general-bounded"),
                        default="bounded")
    parser.add_argument("--pre-normalized-qk", action="store_true", help="consume scaled Q/K directly")
    parser.add_argument("--pre-activated-beta", action="store_true", help="consume beta directly")
    parser.add_argument("--state-v-first", action="store_true")
    parser.add_argument("--return-intermediate-states", action="store_true")
    args = parser.parse_args()
    if args.compact_scan_coverage and args.boundary_sweep:
        parser.error("--compact-scan-coverage replaces --boundary-sweep")
    if args.check_scan_slot and not args.compact_scan_coverage:
        parser.error("--check-scan-slot requires --compact-scan-coverage")
    if (args.pre_normalized_qk or args.pre_activated_beta) and (args.check_training_caches or args.check_scan_slot):
        parser.error("detailed cache and scan-slot checks require the raw Q/K and beta configuration")
    if args.check_training_caches and (not args.check_h0 or args.lower_bound != -5 or args.scale is not None):
        parser.error("--check-training-caches requires --check-h0 and the default scale and lower bound")
    if args.forward_mode not in ("bounded", "general-bounded") and (
        args.check_h0 or args.check_scan_slot or args.check_training_caches
    ):
        parser.error("this gate mode supports the output, final-state and h checks")
    if args.delay_consumer and args.check_h0:
        parser.error("--delay-consumer requires a named forward without per-batch draining")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        run(args)
    finally:
        dist.destroy_process_group()
