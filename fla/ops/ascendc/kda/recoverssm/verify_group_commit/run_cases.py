"""Check frozen Verify + Group Commit cases on CUDA or Ascend. CUDA also times commit + compact."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_kernels import cuda_pair, load_kernels
from gpu_reference import compare_group


ROOT = Path(__file__).resolve().parent
REQUESTS = ("state_indices", "commit_lens", "final_state_indices",
            "boundary_state_indices", "boundary_recovery_lens")


def load_case(folder, spec, device):
    path = folder / spec["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Fixture checksum mismatch: {path}")
    data = {}
    with np.load(path, allow_pickle=False) as arrays:
        for name in arrays.files:
            raw = arrays[name]
            if raw.dtype == np.uint16:
                cpu = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)
            else:
                cpu = torch.from_numpy(raw)
            value = cpu.to(device)
            if name in (*REQUESTS, "initial_state", "conv_state", "kg", "correction"):
                assert torch.equal(value.cpu().view(torch.uint8), cpu.view(torch.uint8)), name
            data[name] = value
    return data


def check_outputs(state, conv, data):
    torch.testing.assert_close(state, data["expected_state"], atol=3e-3, rtol=3e-3)
    assert torch.equal(conv, data["expected_conv"]), "Convolution pool differs"
    written = set(data["final_state_indices"].tolist() + data["boundary_state_indices"].tolist())
    for block in range(state.shape[1]):
        if block not in written:
            assert torch.equal(state[:, block], data["initial_state"][:, block]), block


def context(kernels, spec, state, conv, correction, key, gate, capacity):
    layers = [SimpleNamespace(kv_cache=cache) for cache in zip(conv, state, correction, key, gate)]
    with patch.object(kernels, "is_conv_state_dim_first", return_value=spec["conv_state_layout"] == "PCW"):
        return kernels.KDARecoverSSMCommitContext.create(
            layers, spec_query_len=key.shape[-2], max_num_reqs=capacity)


def check_gpu_pipeline(kernels, spec, data):
    state, conv = data["initial_state"].clone(), data["conv_state"].clone()
    correction = torch.zeros_like(data["correction"])
    packed = torch.zeros_like(data["kg"])
    key, gate = packed.unbind(-2)
    for layer in range(len(state)):
        out = kernels.kda_recoverssm_verify(
            data["q"], data["key"], data["v"], data["raw_g"], data["raw_beta"],
            data["A_log"][layer], data["dt_bias"][layer], spec["lower_bound"],
            state[layer], correction[layer], key[layer], gate[layer],
            data["query_start_loc"], data["state_indices"], key.shape[-2])
        torch.testing.assert_close(out, data["expected_verify"][layer], atol=3e-2, rtol=3e-2)
    assert torch.equal(state, data["initial_state"]), "Verify mutated checkpoint"
    torch.testing.assert_close(correction, data["correction"], atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(packed, data["kg"], atol=3e-5, rtol=3e-5)
    ctx = context(kernels, spec, state, conv, correction, key, gate, len(data["global_num_accepted"]))
    ctx.commit(data["global_num_accepted"], data["state_indices"], data["query_start_loc"],
               request_indices=data.get("request_indices"), block_table=data.get("block_table"),
               num_computed_tokens=data.get("num_computed_tokens"),
               mamba_block_size=8 if spec["align_mode"] else None)
    batch = len(data["state_indices"])
    for name in REQUESTS[1:3]:
        assert torch.equal(getattr(ctx, name)[:batch], data[name]), name
    # The upstream plan can leave a positive distance to the next, unreached boundary.
    boundary = ctx.boundary_state_indices[:batch]
    valid = boundary > kernels.NULL_BLOCK_ID
    assert torch.equal(torch.where(valid, boundary, -1), data["boundary_state_indices"])
    assert torch.equal(torch.where(valid, ctx.boundary_recovery_lens[:batch], 0),
                       data["boundary_recovery_lens"])
    check_outputs(state, conv, data)


def ascend_run(spec, data, state, conv):
    from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused
    k, g = data["kg"].unbind(-2)
    kda_recoverssm_commit_compact_fused(
        list(state.unbind()), list(conv.unbind()), list(data["correction"].unbind()),
        k, g, *(data[name] for name in REQUESTS),
        conv_state_layout=spec["conv_state_layout"])


def time_pair(pair, state, conv, data, warmup, samples):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pair()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    durations = []
    for i in range(warmup + samples):
        state.copy_(data["initial_state"])
        conv.copy_(data["conv_state"])
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        if i >= warmup:
            durations.append(start.elapsed_time(end))
    return durations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "npu"), default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", default="all")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "inputs")
    parser.add_argument("--kernel-file", type=Path, default=ROOT.parent / "recoverssm.py2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--gpu-dir", type=Path, help="CUDA reference NPZ directory for the NPU run")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1:
        parser.error("warmup must be nonnegative and samples must be positive")
    specs = json.loads((args.input_dir / "manifest.json").read_text())
    if args.case != "all" and args.case not in specs:
        parser.error(f"choose all or one of {', '.join(specs)}")
    if args.backend == "cuda":
        torch.cuda.set_device(args.device)
        kernels = load_kernels(args.kernel_file)
    else:
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
    folder = args.output_dir / args.backend
    folder.mkdir(parents=True, exist_ok=True)
    passed = True
    for name, spec in specs.items():
        if args.case not in ("all", name):
            continue
        device = f"{args.backend}:{args.device}"
        data = load_case(args.input_dir, spec, device)
        state, conv = data["initial_state"].clone(), data["conv_state"].clone()
        if args.backend == "cuda":
            check_gpu_pipeline(kernels, spec, data)
            key, gate = data["kg"].unbind(-2)
            pair = cuda_pair(kernels, state, conv, data["correction"], key, gate,
                             [data[n] for n in REQUESTS], spec["conv_state_layout"], spec["align_mode"])
            pair()
        else:
            ascend_run(spec, data, state, conv)
        conv_bits = conv.cpu().view(torch.int16).numpy().view(np.uint16)
        if args.backend == "npu":
            gpu_dir = args.gpu_dir or args.output_dir / "cuda"
            with np.load(args.input_dir / spec["file"], allow_pickle=False) as fixture:
                passed &= compare_group(name, spec, fixture, gpu_dir / (name + ".npz"), state.cpu().numpy(), conv_bits)
        np.savez_compressed(folder / (name + ".npz"), state=state.cpu().numpy(),
                            conv_bf16_bits=conv_bits, backend=args.backend,
                            input_sha256=spec["sha256"])
        print(f"{name}: wrote state and convolution outputs to {folder}", flush=True)
        if args.backend == "cuda":
            ms = time_pair(pair, state, conv, data, args.warmup, args.samples)
            p50, p95 = np.percentile(ms, [50, 95])
            (folder / (name + "-timing.json")).write_text(json.dumps(dict(
                case=name, gpu=torch.cuda.get_device_name(args.device), input_sha256=spec["sha256"],
                scope="CUDA Graph commit + compact", samples_ms=ms, p50_ms=p50, p95_ms=p95), indent=2))
            print(f"  commit + compact: P50={p50:.4f} ms P95={p95:.4f} ms")

    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
