"""Run one ATK operator per NPU and stop the platform on the first failed operator."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys


def run(args):
    active = {}
    ready = range(min(len(args.ops), args.device_count))
    try:
        while ready or active:
            for index in ready:
                op = args.ops[index]
                device = args.device if args.device_count == 1 else index % args.device_count
                print(f"[CI][ATK] Running {op} on {args.platform}, device {device}", flush=True)
                proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("run.py")), "run",
                     "--platform", args.platform, "--op", op, "--device", str(device), "--output", args.output],
                    start_new_session=True,
                )
                active[proc.pid] = (proc, index)

            # Observe completions from any device. Process all available results
            # before starting another operator on a freed device.
            ready = []
            pid, status = os.waitpid(-1, 0)
            while pid:
                proc, index = active[pid]
                proc.returncode = os.waitstatus_to_exitcode(status)
                if proc.returncode:
                    print(f"[CI][ATK] {args.ops[index]} exited with status {proc.returncode}",
                          file=sys.stderr, flush=True)
                    return 1
                del active[pid]
                index += args.device_count
                if index < len(args.ops):
                    ready.append(index)
                if not active:
                    break
                pid, status = os.waitpid(-1, os.WNOHANG)
        return 0
    finally:
        # Include ATK subprocesses belonging to other in-flight operators.
        for pid in active:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for proc, _ in active.values():
            proc.wait()


def terminate(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--device-count", required=True, type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("ops", nargs="+")
    args = parser.parse_args()
    if args.device_count < 1:
        parser.error("--device-count must be positive")
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(run(args))
