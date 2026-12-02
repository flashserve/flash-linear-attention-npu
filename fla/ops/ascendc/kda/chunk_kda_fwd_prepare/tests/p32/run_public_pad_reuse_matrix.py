"""Resumable public V2 complete-call precision and ABBA matrix."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).with_name("compare_public_pad_reuse.py")
SHAPES = ((8192, 96), (4096, 64), (131072, 2))


def cases(phase):
    pairs = (0, 2) if phase == "dense" else (0,) if phase == "k60-packed" else (2,)
    for pair in pairs:
        for dtype in ("bf16", "fp16", "fp32"):
            for mode in ("save", "recompute"):
                for rows, heads in SHAPES:
                    layouts = ("dense",) if phase == "dense" else ("balanced", "mixed")
                    for layout in layouts:
                        lengths = None
                        if layout == "balanced":
                            lengths = f"{rows//4},{rows//4},{rows//4},{rows//4}"
                        elif layout == "mixed":
                            lengths = f"1,63,65,{rows-129}"
                        yield pair, dtype, mode, rows, heads, layout, lengths


def free_and_healthy(device):
    info = subprocess.check_output(["npu-smi", "info"], text=True)
    return (re.search(rf"\| {device}\s+910B3\s+\| OK\s+\|", info) is not None
            and f"No running processes found in NPU {device}" in info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("dense", "k60-packed", "k100-packed"))
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    (root / "perf").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    for pair, dtype, mode, rows, heads, layout, lengths in cases(args.phase):
        name = f"public-k{60 if pair == 0 else 100}-{dtype}-h{heads}-t{rows}-{mode}-{layout}-abba"
        output = root / "perf" / name
        report = output / "result.json"
        if report.is_file() and json.loads(report.read_text()).get("passed"):
            print("SKIP", name, flush=True)
            continue
        for attempt in range(10):
            if free_and_healthy(args.device):
                break
            print("WAIT_DEVICE", args.device, name, attempt + 1, flush=True)
            time.sleep(2)
        else:
            raise RuntimeError(f"device {args.device} occupied/unhealthy before {name}")
        command = [sys.executable, str(SCRIPT), "--pair", str(pair),
                   "--dtype", dtype, "--rows", str(rows), "--heads", str(heads),
                   "--device", str(args.device), "--mode", mode,
                   "--bench", "--output", str(output)]
        if lengths:
            command += ["--lengths", lengths]
        env = os.environ.copy()
        env["ASCEND_VISIBLE_DEVICES"] = str(args.device)
        log = root / "logs" / (name + ".log")
        print("START", name, flush=True)
        with log.open("w") as stream:
            run = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                 env=env, timeout=600)
        if run.returncode or not report.is_file() or not json.loads(report.read_text()).get("passed"):
            print("FAIL", name, str(log), flush=True)
            raise SystemExit(1)
        print("PASS", name, flush=True)


if __name__ == "__main__":
    main()
