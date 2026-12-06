"""Compare stored NPU results against CUDA commit + compact results (NumPy only)."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from gpu_snapshots import Comparison, FIXTURES, MODEL_HASH, TypicalGolden, check_storage, untouched_blocks


def compare_group(name, spec, fixture, gpu_path, state, conv):
    stats = Comparison()
    requests = zip(*(fixture[key] for key in ("state_indices", "commit_lens", "final_state_indices",
                                               "boundary_state_indices", "boundary_recovery_lens")))
    initial = fixture["initial_state"]
    untouched = untouched_blocks(initial.shape[1], requests)
    with np.load(gpu_path, allow_pickle=False) as gpu:
        if "backend" in gpu and gpu["backend"].item() != "cuda":
            raise ValueError(f"{gpu_path}: expected a CUDA reference")
        if gpu["input_sha256"].item() != spec["sha256"]:
            raise ValueError(f"{gpu_path}: GPU input SHA256 mismatch")
        gs, gc = gpu["state"], gpu["conv_bf16_bits"]
        check_storage(state, gs)
        check_storage(initial, gs)
        check_storage(conv, gc)
        check_storage(fixture["conv_state"], gc)
        for layer in range(len(state)):
            stats.layer(layer, state[layer], gs[layer], conv[layer], gc[layer], initial[layer], untouched)
    return stats.report(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("group", "typical"))
    parser.add_argument("--gpu-dir", type=Path, required=True)
    parser.add_argument("--npu-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--allow-legacy-gpu", action="store_true",
                        help="use previously supplied full FP32 NPY dumps without embedded input hashes")
    args = parser.parse_args()
    passed = []
    if args.suite == "group":
        folder = args.input_dir or ROOT / "inputs"
        for name, spec in json.loads((folder / "manifest.json").read_text()).items():
            path = folder / spec["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError(f"{path}: frozen input SHA256 mismatch")
            with np.load(path, allow_pickle=False) as fixture, np.load(
                    args.npu_dir / f"{name}.npz", allow_pickle=False) as npu:
                if "backend" in npu and npu["backend"].item() != "npu":
                    raise ValueError(f"{name}: expected an NPU result")
                if npu["input_sha256"].item() != spec["sha256"]:
                    raise ValueError(f"{name}: NPU input SHA256 mismatch")
                passed.append(compare_group(name, spec, fixture, args.gpu_dir / f"{name}.npz",
                                            npu["state"], npu["conv_bf16_bits"]))
    else:
        folder = args.input_dir or ROOT.parent / "benchmark_inputs"
        for layout, digest in MODEL_HASH.items():
            actual = args.npu_dir / layout
            if (actual / "input.sha256").read_text().strip() != digest:
                raise ValueError(f"{layout}: NPU input SHA256 mismatch")
            gs = TypicalGolden(args.gpu_dir, layout, "float32", digest, 128, args.allow_legacy_gpu)
            state, conv = (np.load(actual / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                           for key in ("state", "conv"))
            fixture_path = folder / f"{layout}.npz"
            if hashlib.sha256(fixture_path.read_bytes()).hexdigest() != FIXTURES[layout]:
                raise ValueError(f"{layout}: frozen input SHA256 mismatch")
            with np.load(fixture_path, allow_pickle=False) as fixture:
                base, initial_conv = fixture["base"], fixture["conv"]
                requests = zip(*(fixture[key] for key in ("state_indices", "commit_lens", "final_indices",
                                                          "boundary_indices", "boundary_lens")))
                untouched = untouched_blocks(len(base), requests)
            if state.shape != (128, *base.shape) or conv.shape != (128, *initial_conv.shape):
                raise ValueError(f"{layout}: incomplete NPU output")
            stats = Comparison()
            for layer in range(128):
                golden, golden_conv = gs.read(layer)
                stats.layer(layer, state[layer], golden, conv[layer], golden_conv,
                            base + np.float32(layer / 1024), untouched)
            passed.append(stats.report(layout))
    return int(not all(passed))


if __name__ == "__main__":
    raise SystemExit(main())
