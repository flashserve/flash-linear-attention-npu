"""Reuse the standalone solve_tri profiles for arch35 smoke."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "common")]

# The standalone module also registers the generator used by the local ATK YAML.
from solve_tri import gen_solve_tri as upstream
from double_benchmark_cases import double_benchmark_cases, write_arch35


def accuracy_cases():
    cases = [upstream._case_json(i, spec) for i, spec in enumerate(upstream.iter_profiles())]
    return double_benchmark_cases(cases)


if __name__ == "__main__":
    write_arch35(upstream.OP_NAME, accuracy_cases)
