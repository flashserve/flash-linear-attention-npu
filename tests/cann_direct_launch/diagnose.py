"""Report raw smoke errors against existing FP64 math; no ATK acceptance gate."""
import argparse
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    reference = root / "tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py"
    tree = ast.parse(reference.read_text(encoding="utf-8"))
    names = {"_as_bool", "_layout_to_bsnd", "_gate_cumsum", "_spans",
             "_stable_causal_scores", "_reference_impl"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(functions) != len(names):
        raise RuntimeError("Existing CPU math changed; review diagnostic dependencies")
    # Reuse the unmodified mathematical functions, without importing/registering
    # ATK executors. This diagnostic does not implement ATK mixed_tolerance_bm.
    namespace = {"torch": torch, "math": math, "Optional": Optional, "_PreparedInputs": object}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(reference), "exec"), namespace)
    saved = torch.load(args.input, map_location="cpu", weights_only=True)
    for name in ("q", "k", "v", "g"):
        if saved[name].shape != (1, 64, 1, 128):
            parser.error("Only the documented dense B1/T64/H1/K128 fixture is implemented")
    inputs = SimpleNamespace(**{name: saved[name].double() for name in ("q", "k", "v", "g", "beta")},
                             A_log=None, dt_bias=None, initial_state=None, cu_seqlens=None,
                             chunk_indices=None, seed=20260810)
    spec = dict(layout="BSND", T=64, chunk_size=64, scale=0.125, use_gate_in_kernel=False,
                disable_recompute=False, return_intermediate_states=False,
                state_v_first=False, output_final_state=False)
    golden = namespace["_reference_impl"](inputs, spec)
    report = {"kind": "diagnostic_only_not_atk_acceptance"}
    for name, expected in zip(("o", "aqk", "akk"), (golden[0], golden[3], golden[4])):
        actual = saved[name].double()
        if actual.shape != expected.shape:
            raise RuntimeError(f"Output shape mismatch for {name}")
        error = (actual - expected).abs()
        report[name] = {"elements": actual.numel(), "nonfinite": int((~actual.isfinite()).sum()),
                        "max_abs": error.max().item(), "mean_abs": error.mean().item(),
                        "relative_l2": ((actual - expected).norm() / expected.norm()).item()}
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
