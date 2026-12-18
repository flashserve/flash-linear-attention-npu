"""Verify saved DUT and low-precision outputs against the CPU benchmark."""

from pathlib import Path

import torch


def _stats(actual: torch.Tensor, golden: torch.Tensor) -> dict[str, float]:
    actual_f = actual.float()
    golden_f = golden.float()
    diff = (actual_f - golden_f).abs()
    rel = diff / golden_f.abs().clamp_min(1e-12)
    return {
        "max_re": float(rel.max()),
        "avg_re": float(rel.mean()),
        "rmse": float(diff.pow(2).mean().sqrt()),
    }


def _ratio(actual: float, benchmark: float) -> float:
    if benchmark == 0:
        return 0.0 if actual == 0 else float("inf")
    return actual / benchmark


def _files(root, role):
    files = {}
    for path in (root / role).rglob("output_*.pt"):
        key = int(path.parent.name), path.name
        if key in files:
            raise ValueError(f"Duplicate {role} output: {key}")
        files[key] = path
    return files


def failed_output_ids(root: Path, cases, evidence):
    """Return numerical failures only after checking every saved tensor."""
    roles = [_files(root, name) for name in ("npu_npu_dut", "cpu_cpu_golden", "cpu_benchmark")]
    expected = {case["id"]: case for case in cases}
    shapes = {(case["id"], f"output_{i}.pt"): shape
              for case, record in zip(cases, evidence, strict=True)
              for i, shape in enumerate(record["shapes"])}
    if any(outputs.keys() != shapes.keys() for outputs in roles):
        raise ValueError(f"Incomplete saved ATK outputs in {root}")
    failed = set()
    for key in sorted(roles[0]):
        case_id, filename = key
        # ATK writes protocol-4 tensors into this run's fresh, private output directory.
        dut, low, gold = (torch.load(outputs[key], map_location="cpu", weights_only=False) for outputs in roles)
        if any(list(t.shape) != shapes[key] for t in (dut, low, gold)):
            raise ValueError(f"Saved output shape mismatch: {key}")
        limits = expected[case_id]["standard"]["acc"]["cv_fused_double_benchmark"]
        actual, baseline = _stats(dut, gold), _stats(low, gold)
        ratios = {name: _ratio(actual[metric], baseline[metric]) for name, metric in (
            ("max_re_ratio", "max_re"), ("avg_re_ratio", "avg_re"), ("root_mean_squared_ratio", "rmse"))}
        passed = all(value <= limits[name] for name, value in ratios.items()) and torch.isfinite(dut).all().item()
        print(f"saved output {case_id} {filename}: {ratios} pass={passed}", flush=True)
        if not passed:
            failed.add(case_id)
    print(f"Saved DUT outputs: {len(expected) - len(failed)}/{len(expected)} passed", flush=True)
    return failed


def check_saved_outputs(root: Path, cases, evidence):
    failed = failed_output_ids(root, cases, evidence)
    if failed:
        raise ValueError(f"Saved DUT output comparison failed for case IDs {sorted(failed)}")
