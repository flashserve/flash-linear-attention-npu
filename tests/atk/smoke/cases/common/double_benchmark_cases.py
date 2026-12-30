"""Serialize an existing ATK accuracy matrix for A5 CPU double benchmarking."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from smoke_manifest import make_group, write_manifest


def double_benchmark_cases(cases):
    for case in cases:
        case["api_type"] = "fla_smoke"
        case["standard"]["acc"] = {
            "cv_fused_double_benchmark": {
                "max_re_ratio": 5,
                "avg_re_ratio": 1.5,
                "root_mean_squared_ratio": 1.5,
            }
        }
    return cases


def write_arch35(op, build_cases, **subsets):
    parser = argparse.ArgumentParser(description=f"Generate {op} CPU double benchmark cases.")
    parser.add_argument("--smoke-arch", choices=("arch35",), required=True)
    parser.add_argument("--output", type=Path, required=True)
    if subsets:
        parser.add_argument("--subset", choices=("smoke", *subsets), default="smoke")
    args = parser.parse_args()
    if subsets and args.subset != "smoke":
        build_cases = subsets[args.subset]
    cases = build_cases()
    group = make_group(f"{op}-{args.smoke_arch}-upstream", f"executor_{op}.py", "native", cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(args.output, [group])
