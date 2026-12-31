"""Run with a #24276 model checkout and an installed FLA wheel on the same NPU."""

import argparse
import importlib
import json
import statistics
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from fla_npu.ops.ascendc import causal_conv1d_update, npu_glm_kda_pd_verify


@torch.inference_mode()
def compare(args):
    torch.npu.set_device(args.device)
    torch.manual_seed(1375)
    if args.standalone_model_module:
        model = importlib.import_module(args.standalone_model_module)
        verify, norm = model.kda_recoverssm_verify, model.rms_norm_gated
    else:
        from vllm_ascend.ops.triton.kda.kda import rms_norm_gated as norm
        from vllm_ascend.ops.triton.kda.recoverssm import (
            kda_recoverssm_verify as verify,
        )
    c, b, p = args.capacity, len(args.lengths), max(args.pages, len(args.lengths) + 1)
    t = sum(args.lengths)
    assert t <= c and all(0 <= x <= 6 for x in args.lengths)
    opts = {"device": "npu", "dtype": torch.bfloat16}

    def rand(*shape):
        return torch.randn(*shape, **opts).mul_(0.25)

    qkv, g, beta, gate = (
        rand(c, 24576),
        rand(1, c, 64, 128),
        rand(1, c, 64),
        rand(c, 64, 128),
    )
    taps = rand(4, 24576)
    a, bias, gamma = rand(64).float(), rand(8192).float(), rand(128).float()
    state = rand(p, 64, 128, 128)
    initial = rand(p, 8, 24576)
    starts = torch.tensor(
        [0] + list(accumulate(args.lengths)), device="npu", dtype=torch.int32
    )
    pages = torch.arange(p - 1, p - 1 - b, -1, device="npu", dtype=torch.int32)
    accepted = torch.arange(b, device="npu", dtype=torch.int32) % 6 + 1
    if args.null:
        pages[-1] = 0
    rr = max(40, b)

    def buffers():
        return (
            initial.clone(),
            torch.full((rr, 64, 6, 128), 0.25, device="npu"),
            torch.full((rr, 64, 6, 256), 0.25, **opts),
            torch.full((rr, 64, 6, 128), 0.25, **opts),
            torch.full((rr, 64, 6, 128), 0.25, **opts),
        )

    old, new = buffers(), buffers()
    frozen = state.clone()
    shared_conv = torch.zeros_like(qkv) if args.shared_conv else None
    new_state = state
    if args.padded:
        # Exercise physical page/head padding independently of the convolution used by the baseline.
        history_store = torch.full((p, 9, 24592), 3, **opts)
        history_view = history_store[:, :8, :24576]
        history_view.copy_(initial)
        new = (history_view, *new[1:])
        checkpoint_store = torch.full((p, 65, 129, 128), 3, **opts)
        new_state = checkpoint_store[:, :64, :128]
        new_state.copy_(state)
        page_table = torch.stack((pages, pages + 1), dim=-1)
        pages = page_table[:, 0]

    def triton_segment():
        hist, corr, kg, dec, nk = old
        core = torch.zeros((1, c, 64, 128), **opts)
        convolved = (
            torch.zeros_like(qkv[:t]) if shared_conv is None else shared_conv[:t]
        )
        causal_conv1d_update(
            qkv[:t],
            hist,
            taps,
            activation="silu",
            conv_state_indices=pages.contiguous(),
            num_accepted_tokens=accepted,
            query_start_loc=starts,
            null_block_id=0,
            out=convolved,
        )
        q, k, v = (f.unsqueeze(0) for f in convolved.view(t, 3, 64, 128).unbind(1))
        result = verify(
            q,
            k,
            v,
            g[:, :t],
            beta[:, :t],
            a,
            bias,
            -5.0,
            state,
            corr,
            kg,
            starts,
            pages,
            6,
            decay_cache=dec,
            normalized_key_cache=nk,
        )
        core[:, :t].copy_(result)
        return norm(core, gate, gamma, None, activation="sigmoid", eps=1e-6).view(
            c, 64, 128
        )

    def candidate():
        hist, corr, kg, dec, nk = new
        return npu_glm_kda_pd_verify(
            qkv,
            g,
            beta,
            gate,
            taps,
            hist,
            a,
            bias,
            gamma,
            new_state,
            starts,
            pages,
            accepted,
            corr,
            kg,
            dec,
            nk,
        )

    def check(first, second):
        errors = {}
        for name, x, y in zip(
            (
                "gated",
                "history",
                "correction",
                "raw_key_and_gate",
                "decay",
                "normalized_key",
            ),
            (first, *old),
            (second, *new),
        ):
            errors[name] = float((x.float() - y.float()).abs().max())
            if name in ("history", "raw_key_and_gate"):
                torch.testing.assert_close(x, y, atol=0, rtol=0)
            else:
                torch.testing.assert_close(x, y, atol=0.008, rtol=0.01)
        torch.testing.assert_close(state, frozen, atol=0, rtol=0)
        if args.padded:
            torch.testing.assert_close(new_state, frozen, atol=0, rtol=0)
            for guard in (
                history_store[:, 8],
                history_store[:, :8, 24576:],
                checkpoint_store[:, 64],
                checkpoint_store[:, :64, 128],
            ):
                assert bool((guard == 3).all()), "write in page or row padding"
        return errors

    first, second = triton_segment(), candidate()
    errors = check(first, second)
    if args.cpu:
        from cpu_reference import reference

        hist = initial.cpu()
        records = [
            torch.full(x.shape, 0.25, device="cpu", dtype=x.dtype) for x in new[1:]
        ]
        cpu_out = reference(
            qkv.cpu(),
            g.cpu(),
            beta.cpu(),
            gate.cpu(),
            taps.cpu(),
            hist,
            a.cpu(),
            bias.cpu(),
            gamma.cpu(),
            state.cpu(),
            starts.cpu(),
            pages.cpu(),
            accepted.cpu(),
            *records,
        )
        cpu_errors = {}
        for name, actual, expected in zip(
            (
                "gated",
                "history",
                "correction",
                "raw_key_and_gate",
                "decay",
                "normalized_key",
            ),
            (second, *new),
            (cpu_out, hist, *records),
        ):
            delta = (actual.cpu().float() - expected.float()).abs()
            cpu_errors[name] = float(delta.max())
            torch.testing.assert_close(actual.cpu(), expected, atol=0.008, rtol=0.01)
        errors["cpu"] = cpu_errors
    print("eager errors", errors, flush=True)
    if args.lifecycle:
        if args.standalone_model_module:
            context = model.KDARecoverSSMCommitContext
        else:
            from vllm_ascend.ops.triton.kda.recoverssm import (
                KDARecoverSSMCommitContext as context,
            )
        # Capture once. Change device metadata and compare replay with the model's eager route.
        replay = torch.npu.NPUGraph()
        with torch.npu.graph(replay):
            output = candidate()
        for dst in (old, new):
            dst[0].copy_(initial)
            for record_buffer in dst[1:]:
                record_buffer.fill_(0.25)
        lengths = [max(0, x - 1) for x in args.lengths]
        t = sum(lengths)
        if not t:
            raise ValueError(
                "lifecycle test needs a nonempty shortened verification window"
            )
        starts.copy_(
            torch.tensor(
                [0] + list(accumulate(lengths)), dtype=torch.int32, device="npu"
            )
        )
        pages.copy_(torch.arange(1, b + 1, dtype=torch.int32, device="npu"))
        accepted.fill_(2)
        replay.replay()
        changed = check(triton_segment(), output)
        # Exercise the model's unmodified accepted-state recovery with an aligned
        # boundary, one rejected row (for B>1), and a distinct final page.
        recovered = []
        for hist, corr, kg, dc, nk in (old, new):
            st = state.clone()
            conv_hist = hist.clone()
            rec = SimpleNamespace(
                correction=corr, key_gate=kg, decay_cache=dc, normalized_key_cache=nk
            )
            tensors = (conv_hist, st)
            if not args.standalone_model_module:
                from vllm.model_executor.layers.mamba.mamba_utils import (
                    is_conv_state_dim_first,
                )

                if is_conv_state_dim_first():
                    tensors = (conv_hist.transpose(-1, -2), st)
            ctx = context.create(
                [SimpleNamespace(kv_cache=tensors, recoverssm_records=rec)],
                spec_query_len=6,
                max_num_reqs=b,
            )
            count = torch.tensor(
                [min(3, x) if i % 2 == 0 else 0 for i, x in enumerate(lengths)],
                dtype=torch.int32,
                device="npu",
            )
            table = torch.stack((pages, torch.full_like(pages, p - 1)), dim=1)
            ctx.commit(
                count,
                pages,
                starts,
                block_table=table,
                num_computed_tokens=torch.full_like(pages, 7),
                mamba_block_size=8,
            )
            recovered.append((conv_hist, st))
        torch.testing.assert_close(recovered[0][0], recovered[1][0], atol=0, rtol=0)
        torch.testing.assert_close(
            recovered[0][1], recovered[1][1], atol=0.002, rtol=0.01
        )
        return {
            "eager_errors": errors,
            "changed_graph_errors": changed,
            "commit_max_abs": float(
                (recovered[0][1].float() - recovered[1][1].float()).abs().max()
            ),
        }
    if args.accuracy_only:
        return {"errors": errors}
    graphs = []
    buf = []
    for fn in (triton_segment, candidate):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(args.calls):
                y = fn()
        graphs.append(graph)
        buf.append(y)
    samples = [[], []]
    for step in range(6 + args.samples):
        for idx in (step % 2, 1 - step % 2):
            for dst in (old if idx == 0 else new)[:1]:
                dst.copy_(initial)
            beg, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            beg.record()
            graphs[idx].replay()
            end.record()
            end.synchronize()
            if step >= 6:
                samples[idx].append(beg.elapsed_time(end) * 1000 / args.calls)
    replay_errors = check(buf[0], buf[1])
    medians = list(map(statistics.median, samples))
    return {
        "device": torch.npu.get_device_name(args.device),
        "capacity": c,
        "pages": p,
        "lengths": args.lengths,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "calls": args.calls,
        "shared_conv": args.shared_conv,
        "eager_errors": errors,
        "replay_errors": replay_errors,
        "triton_us": medians[0],
        "fla_us": medians[1],
        "speedup": medians[0] / medians[1],
        "triton_samples_us": samples[0],
        "fla_samples_us": samples[1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--standalone-model-module")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--capacity", type=int, default=192)
    parser.add_argument("--pages", type=int, default=8)
    parser.add_argument("--lengths", type=int, nargs="+", default=[6])
    parser.add_argument("--null", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--padded", action="store_true")
    parser.add_argument(
        "--shared-conv",
        action="store_true",
        help="Use a preallocated convolution output on the baseline",
    )
    parser.add_argument("--accuracy-only", action="store_true")
    parser.add_argument("--lifecycle", action="store_true")
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = compare(args)
    print(json.dumps(result), flush=True)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
