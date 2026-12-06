"""Run the typical and rounding tests on CUDA."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
OP_PATH = Path("fla/ops/ascendc/kda/recoverssm")
IN_REPO = (HERE / "recoverssm.py2").is_file()
ROOT = HERE.parents[len(OP_PATH.parts) - 1] if IN_REPO else HERE
OP = ROOT / OP_PATH
SCRIPTS = ROOT / "tests/atk/kda_recoverssm_commit_compact_fused/scripts"


def verify():
    if IN_REPO:
        from gpu_snapshots import FIXTURES

        files = [(OP / "benchmark_inputs" / f"{layout}.npz", digest) for layout, digest in FIXTURES.items()]
    else:
        files = []
        for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            files.append((ROOT / name, digest))
    for path, expected in files:
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != expected:
            raise SystemExit(f"SHA256 mismatch: {path}")
    print(f"Verified {len(files)} files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("fp32", "bf16", "rounding", "benchmark", "verify"))
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--output-dir", type=Path, default=HERE / "gpu_outputs")
    args = parser.parse_args()
    if args.suite == "verify":
        verify()
        return
    if args.device < 0:
        parser.error("--device must be nonnegative")
    output = args.output_dir.resolve()
    if args.suite == "benchmark":
        command = [OP / "benchmark_gpu_commit.py2", "--case", "both", "--output-dir", output / "benchmark"]
    else:
        script = "run_rounding.py" if args.suite == "rounding" else f"run_typical_{args.suite}.py"
        command = [SCRIPTS / script, "--backend", "cuda", "--gpu-dir", output]
    subprocess.run([sys.executable, *command, "--device", str(args.device)], check=True)


if __name__ == "__main__":
    main()
