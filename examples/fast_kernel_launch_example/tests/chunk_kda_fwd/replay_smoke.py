# Copyright (c) 2026 Tianjin University, Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Replay every KDA forward smoke input against the public Python API.

This optional comparison uses the ATK executor's original input generator.
It does not run, change or replace the ATK CPU benchmark.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from test_chunk_kda_fwd import BF16, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("arch22", "arch35"))
    opts = parser.parse_args()
    cases = Path(__file__).resolve().parents[4] / "tests/atk/smoke/cases"
    sys.path.insert(0, str(cases / "chunk_kda_fwd_fused"))
    from executor_chunk_kda_fwd import _legacy_inputs, _public_kwargs

    groups = json.loads((cases / "chunk_kda_fwd" / opts.arch / "cases.json").read_text(encoding="utf-8"))
    total = passed = 0
    marker = torch.zeros(1, device="npu:0", dtype=BF16)
    for group in groups:
        assert group["count"] == len(group["cases"])
        for case in group["cases"]:
            total += 1
            spec = json.loads(next(x["range_values"] for x in case["inputs"] if x["name"] == "case_spec"))
            inputs = _legacy_inputs(spec, marker, high_precision=False, seed=int(spec["seed"]))
            kw = _public_kwargs(inputs, spec)
            kw.update(allow_neg_eigval=spec.get("allow_neg_eigval", False), use_exp2=spec.get("use_exp2", True),
                      scale=spec["scale"], chunk_size=spec["chunk_size"])
            try:
                compare((inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta), kw)
            except (RuntimeError, AssertionError) as error:
                print("FAIL", case["name"], spec["seed"], error, flush=True)
            else:
                print("PASS", case["name"], spec["seed"], flush=True)
                passed += 1
    print(f"{passed}/{total} passed")
    assert passed == total and total > 0


if __name__ == "__main__":
    main()
