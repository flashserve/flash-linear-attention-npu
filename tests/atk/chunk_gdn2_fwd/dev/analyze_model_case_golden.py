"""Diagnostic full-data DUT/CPU metrics for model cases with an invalid FLA bench.

No new precision acceptance threshold is introduced. CPU golden was computed in
FP64 and serialized as FP32 by the retained model runner.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import numpy as np
import torch


def compare(dut_path, golden_path):
    actual = torch.load(dut_path, map_location="cpu", weights_only=True, mmap=True).reshape(-1)
    golden = torch.load(golden_path, map_location="cpu", weights_only=True, mmap=True).reshape(-1)
    assert actual.shape == golden.shape
    n = actual.numel()
    square_error = square_golden = absolute_error = dot = square_actual = 0.0
    max_absolute_error = max_absolute_golden = 0.0
    finite = 0
    # Bounded-memory, full-data reductions; avoid materializing large FP64 copies.
    for begin in range(0, n, 1 << 20):
        a = actual[begin:begin + (1 << 20)].float().numpy().astype(np.float64)
        g = golden[begin:begin + (1 << 20)].float().numpy().astype(np.float64)
        finite += int((np.isfinite(a) & np.isfinite(g)).sum())
        error = a - g
        square_error += float(np.sum(error * error))
        square_golden += float(np.sum(g * g))
        square_actual += float(np.sum(a * a))
        dot += float(np.sum(a * g))
        absolute_error += float(np.sum(np.abs(error)))
        max_absolute_error = max(max_absolute_error, float(np.max(np.abs(error))))
        max_absolute_golden = max(max_absolute_golden, float(np.max(np.abs(g))))
    return dict(count=n, finite_pairs=finite, rmse=(square_error/n)**0.5,
                mean_absolute_error=absolute_error/n, max_absolute_error=max_absolute_error,
                golden_rms=(square_golden/n)**0.5, golden_max_abs=max_absolute_golden,
                relative_l2_error=(square_error/square_golden)**0.5,
                cosine_similarity=dot/(square_actual*square_golden)**0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    records = []
    for cid in ("sow_07", "sow_13", "sow_19", "sow_20"):
        outputs = {}
        for name in ("attn_out", "final_state"):
            folder = args.run_dir / cid
            outputs[name] = compare(folder/f"{name}_dut.pt", folder/f"{name}_cpu_fp64.pt")
        records.append(dict(case_id=cid, outputs=outputs))
        print(json.dumps(records[-1]), flush=True)
    report = dict(scope="Diagnostic closeness only; not CT L1 acceptance", cases=records,
                  golden="independent CPU FP64 computation, serialized as FP32")
    (args.run_dir/"dut_vs_cpu_diagnostic.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
