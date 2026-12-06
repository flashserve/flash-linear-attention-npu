"""Run the frozen A2 model inputs on the original CUDA kernels or the public NPU operator."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from gpu_validation import (Comparison, FIXTURES, MODEL_HASH, TypicalGolden, add_options, input_digest, save_layer,
                            setup, storage, untouched_blocks)


LAYERS = 128
INPUT_DIR = (Path(__file__).resolve().parents[4]
             / "fla/ops/ascendc/kda/recoverssm/benchmark_inputs")
REQUESTS = ("state_indices", "commit_lens", "final_indices", "boundary_indices", "boundary_lens")


def load_inputs(folder, layout):
    path = folder / f"{layout}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FIXTURES[layout]:
        raise ValueError(f"{path}: SHA256 does not match the frozen A2 input")
    with np.load(path, allow_pickle=False) as arrays:
        return {name: torch.from_numpy(arrays[name]) for name in (*REQUESTS, "base", "correction", "kg", "conv")}


@torch.inference_mode()
def prepare_typical(commit, inputs, layout, dtype, device, *, with_digest=False):
    base = inputs["base"]
    correction = inputs["correction"].to(dtype)
    packed_kg = inputs["kg"].to(dtype)
    conv = inputs["conv"].to(dtype)
    metadata = [inputs[name] for name in REQUESTS]
    requests = list(zip(*(value.tolist() for value in metadata)))

    # Match the A2 model: add the layer offset in FP32 before casting to the tested dtype.
    def initial_layer(layer):
        return (base + layer / 1024).to(dtype)

    states = [initial_layer(layer).to(device) for layer in range(LAYERS)]
    corrections = correction.to(device).repeat(LAYERS, 1, 1, 1, 1).unbind(0)
    histories = conv.to(device).repeat(LAYERS, 1, 1, 1).unbind(0)
    kg = packed_kg.to(device).repeat(LAYERS, 1, 1, 1, 1, 1)
    k, g = kg.unbind(dim=-2)
    print(f"{layout.upper()} {dtype}: D={LAYERS} B={len(requests)} P={base.size(0)} "
          f"H=6 S=8 K=V=128 C=4 W=80 accepted={sum(row[1] for row in requests)}", flush=True)
    request_tensors = [m.to(device) for m in metadata]

    def launch():
        return commit(states, histories, corrections, k, g, *request_tensors, conv_state_layout=layout.upper())

    prepared = (launch, states, histories, initial_layer, requests)
    if with_digest:
        return (*prepared, input_digest(request_tensors, states, corrections, kg, histories))
    return prepared


@torch.inference_mode()
def run_layout(commit, args, layout, dtype_name, device):
    inputs = load_inputs(args.input_dir, layout)
    dtype = getattr(torch, dtype_name)
    launch, states, histories, initial_layer, requests, digest = prepare_typical(
        commit, inputs, layout, dtype, device, with_digest=True)
    if dtype == torch.float32 and digest != MODEL_HASH[layout]:
        raise ValueError(f"{layout}: device inputs differ from the frozen A2 FP32 tensors")
    if args.backend == "npu":
        golden = TypicalGolden(args.gpu_dir, layout, dtype_name, digest, LAYERS, args.allow_legacy_gpu)
    if launch() is not None:
        raise AssertionError("The in-place operator must return None")
    if args.backend == "cuda":
        folder = args.gpu_dir / dtype_name / layout / "serial"
        for layer in range(LAYERS):
            save_layer(folder / f"layer_{layer:03d}.npz", layer, digest, states[layer], histories[layer])
        print(f"{layout.upper()} {dtype_name}: wrote {LAYERS} CUDA layers to {folder}, input_sha256={digest}")
        return True

    stats = Comparison()
    untouched = untouched_blocks(inputs["base"].shape[0], requests)
    for layer in range(LAYERS):
        state, conv = golden.read(layer)
        stats.layer(layer, storage(states[layer]), state, storage(histories[layer]), conv,
                    storage(initial_layer(layer)), untouched)
    return stats.report(f"{layout.upper()} {dtype_name}")


def main(dtype_name):
    parser = argparse.ArgumentParser(description=f"典型 {dtype_name} 用例，逐层对照 GPU 的 commit + compact 输出")
    add_options(parser)
    parser.add_argument("--layout", choices=("both", "pcw", "pwc"), default="both")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="包含冻结 pcw.npz、pwc.npz 的目录")
    parser.add_argument("--allow-legacy-gpu", action="store_true", help="允许读取无摘要的旧 FP32 全层 NPY")
    args = parser.parse_args()
    device, commit = setup(args)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    layouts = FIXTURES if args.layout == "both" else (args.layout,)
    passed = [run_layout(commit, args, layout, dtype_name, device) for layout in layouts]
    return 0 if all(passed) else 1
