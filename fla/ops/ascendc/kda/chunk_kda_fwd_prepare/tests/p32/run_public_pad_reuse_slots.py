"""Resumable public V2 explicit-slot and original-naive small matrix."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from run_public_pad_reuse_matrix import free_and_healthy


SCRIPT = Path(__file__).with_name("compare_public_pad_reuse.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    (root / "perf").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    for pair in (0, 2):
        for dtype in ("bf16", "fp16", "fp32"):
            for mode in ("save", "recompute"):
                for layout in ("dense", "mixed"):
                    name = f"slots-k{60 if pair == 0 else 100}-{dtype}-{mode}-{layout}"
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
                               "--dtype", dtype, "--rows", "258", "--heads", "3",
                               "--device", str(args.device), "--mode", mode,
                               "--slots", "--naive", "--output", str(output)]
                    if layout == "mixed":
                        command += ["--lengths", "1,63,65,129"]
                    env = os.environ.copy()
                    env["ASCEND_VISIBLE_DEVICES"] = str(args.device)
                    log = root / "logs" / (name + ".log")
                    print("START", name, flush=True)
                    with log.open("w") as stream:
                        run = subprocess.run(command, stdout=stream,
                                             stderr=subprocess.STDOUT, env=env,
                                             timeout=600)
                    if run.returncode or not report.is_file() or not json.loads(report.read_text()).get("passed"):
                        print("FAIL", name, str(log), flush=True)
                        raise SystemExit(1)
                    print("PASS", name, flush=True)


if __name__ == "__main__":
    main()
