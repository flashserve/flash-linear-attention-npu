"""Compare one saved GDN2 output using installed CT L1; exit 1 for precision failure."""

import argparse
from dataclasses import asdict, is_dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path


def json_value(value):
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if hasattr(value, "item"):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, help="Saved DUT output")
    parser.add_argument("gt", type=Path, help="Independent high-precision CPU truth")
    parser.add_argument("bench", type=Path, help="Fixed-version FLA reference output")
    parser.add_argument("--dtype", required=True, choices=("bfloat16", "float16", "float32"),
                        help="Logical dtype of the output, even if BF16 was saved as FP32")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    # Comparison is CPU-only; do not import the NPU backend or change the installed environment.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import numpy as np
    import torch
    from ct.dual_compare import DualBenchmarkValidator, resolve_dual_config

    def load(path):
        if path.suffix == ".npy":
            value = np.load(path, allow_pickle=False)
        elif path.suffix in (".pt", ".pth"):
            tensor = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Expected one Tensor in {path}")
            tensor = tensor.detach()
            value = (tensor.float() if tensor.dtype == torch.bfloat16 else tensor).numpy()
        else:
            raise ValueError(f"Unsupported output file: {path}")
        if value.size == 0 or value.dtype.kind not in "f":
            raise ValueError(f"Expected a nonempty floating-point output in {path}")
        return value

    test, gt, bench = (load(path) for path in (args.test, args.gt, args.bench))
    if test.shape != gt.shape or test.shape != bench.shape:
        raise ValueError(f"Output shapes differ: {test.shape}, {gt.shape}, {bench.shape}")
    config, _ = resolve_dual_config(level="L1", dtype=args.dtype)
    result = DualBenchmarkValidator(config).compare(test, gt, bench)
    report = json_value({"ct_version": importlib.metadata.version("ct-tool"),
                         "level": "L1", "logical_output_dtype": args.dtype,
                         "shape": test.shape, "config": config,
                         "inputs": {"test": str(args.test.resolve()), "gt": str(args.gt.resolve()),
                                    "bench": str(args.bench.resolve())}, "result": result})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"CT L1 {'PASS' if result['success'] else 'FAIL'}; report={args.report}")
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
