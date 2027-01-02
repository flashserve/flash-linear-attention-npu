"""Run CT dual L1 on a saved GDN2 reference case, with explicit result roles.

Without --dut-dir this validates only the CPU candidate against fixed FLA.
An AscendC acceptance report requires genuine DUT outputs and their input hash.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dut-dir", type=Path,
                        help="DUT tensors plus input_manifest.json recording input_sha256")
    args = parser.parse_args()
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch
    from cpu_reference import chunk_reference

    reference = args.reference_dir.resolve()
    input_path = reference / "inputs.pt"
    input_hash = sha256(input_path)
    source_report = json.loads((reference / "reference_report.json").read_text())
    if source_report.get("fla_commit") != "b0de6fc886300ef99b019591cd67abca3f77527b":
        raise ValueError("Unsupported FLA reference version")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate = None
    if args.dut_dir is None:
        # Older probe bundles did not save scale; the fixed default is K**-0.5.
        data = torch.load(input_path, map_location="cpu", weights_only=True)
        candidate = chunk_reference(**data)
        role = "cpu_candidate_only"
    else:
        witness = json.loads((args.dut_dir / "input_manifest.json").read_text())
        if witness.get("input_sha256") != input_hash:
            raise ValueError("DUT and reference must read the same saved inputs.pt")
        role = "ascendc_dut"
        if witness.get("implementation_role") != role:
            raise ValueError("DUT manifest must identify the AscendC implementation")

    outputs = {}
    for index, name in enumerate(("attn_out", "final_state")):
        bench = reference / f"{name}_fla.pt"
        truth = reference / f"{name}_cpu_fp64.pt"
        actual_bench = torch.load(bench, map_location="cpu", weights_only=True)
        dtype = str(actual_bench.dtype).removeprefix("torch.")
        if candidate is not None:
            test = args.output_dir / f"{name}_cpu_candidate.pt"
            torch.save(candidate[index].to(actual_bench.dtype), test)
        else:
            test = args.dut_dir / f"{name}_dut.pt"
        # An absent DUT output is an error, never silently replaced by FLA.
        if not test.is_file():
            raise FileNotFoundError(test)
        report_path = args.output_dir / f"{name}_ct_l1.json"
        process = subprocess.run([
            sys.executable, str(Path(__file__).with_name("compare_l1.py")),
            str(test), str(truth), str(bench), "--dtype", dtype,
            "--report", str(report_path),
        ], check=False)
        if process.returncode not in (0, 1) or not report_path.is_file():
            raise RuntimeError(f"CT execution failed for {name}: exit {process.returncode}")
        report = json.loads(report_path.read_text())
        success = bool(report["result"]["success"])
        if success != (process.returncode == 0):
            raise RuntimeError("CT wrapper exit status disagrees with structured result")
        outputs[name] = {
            "success": success, "logical_dtype": dtype,
            "test_sha256": sha256(test), "gt_sha256": sha256(truth),
            "bench_sha256": sha256(bench), "report": report_path.name,
        }
    report = {
        "comparison": "CT dual L1", "ct_version": importlib.metadata.version("ct-tool"),
        "implementation_role": role, "input_sha256": input_hash,
        "reference_commit": source_report["fla_commit"],
        "reference_report_sha256": sha256(reference / "reference_report.json"),
        "outputs": outputs, "success": all(item["success"] for item in outputs.values()),
        "ascendc_acceptance": role == "ascendc_dut" and all(item["success"] for item in outputs.values()),
        "scope": "attn_out/final_state only; saved intermediates and mixed tolerance are separate checks",
    }
    (args.output_dir / "dual_benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
