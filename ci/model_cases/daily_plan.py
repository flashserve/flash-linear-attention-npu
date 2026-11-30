"""Resolve one shared KDA smoke plan for A2, A5 and the CPU reference."""

import hashlib
from random import Random


FIXED_BOUNDS = {"glm-flash": -5.0, "case1": -2.5, "bailing-v3-h2": -0.01}
# Integer hundredths ensure that rounding cannot turn a valid input into zero.
BOUND_RANGES = ((-500, -301), (-300, -101), (-100, -1))
# Preserve the stratified lower bounds from the 2026-11-30 plan.
BOUND_SAMPLING_SEED = 20261130


def daily_plan(catalog, day):
    cases = catalog["cases"]
    ids = [case["id"] for case in cases]
    if len(set(ids)) != 39 or len(ids) != 39 or not FIXED_BOUNDS.keys() <= set(ids):
        raise ValueError("Expected the 39 model cases including the three fixed cases")
    rng = Random(BOUND_SAMPLING_SEED)
    sampled_ids = sorted(set(ids) - FIXED_BOUNDS.keys())
    rng.shuffle(sampled_ids)
    bounds = dict(FIXED_BOUNDS)
    for group, (start, end) in enumerate(BOUND_RANGES):
        samples = rng.sample(range(start, end + 1), 12)
        for case_id, hundredths in zip(sampled_ids[group * 12:(group + 1) * 12], samples):
            bounds[case_id] = hundredths / 100
    resolved = []
    for case in cases:
        case_id = case["id"]
        tensor_seed = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], "big")
        resolved.append(dict(case, lower_bound=bounds[case_id], tensor_seed=tensor_seed))
    return {
        "date": day.isoformat(), "sampling_seed": BOUND_SAMPLING_SEED, "safe_gate": True,
        "head_dim": catalog["head_dim"], "cases": resolved, "cu_seqlens": catalog["cu_seqlens"],
    }
