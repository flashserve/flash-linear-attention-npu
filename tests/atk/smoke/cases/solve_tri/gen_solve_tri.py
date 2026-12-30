"""Generate SolveTri smoke cases from each architecture's standalone profiles."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1]), str(HERE.parent / "common")]

# The standalone module also registers the generator used by the local ATK YAML.
from solve_tri import gen_solve_tri, gen_solve_tri_a2
from double_benchmark_cases import double_benchmark_cases
from smoke_manifest import make_group, write_manifest

PROFILES = {"arch22": gen_solve_tri_a2, "arch35": gen_solve_tri}


def accuracy_cases(arch):
    upstream = PROFILES[arch]
    # A2 double-benchmark smoke covers only the 64-wide path. Preserve the upstream IDs and seeds.
    cases = [
        upstream._case_json(i, spec) for i, spec in enumerate(upstream.iter_profiles())
        if arch != "arch22" or spec["chunk_size"] == 64
    ]
    return double_benchmark_cases(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-arch", choices=PROFILES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    group = make_group(f"solve_tri-{args.smoke_arch}-upstream", "executor_solve_tri.py",
                       "native", accuracy_cases(args.smoke_arch))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(args.output, [group])
