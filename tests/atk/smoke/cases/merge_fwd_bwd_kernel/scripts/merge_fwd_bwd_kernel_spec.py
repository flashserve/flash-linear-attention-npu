"""Merge operator profile normalization and rank constraints shared with the CPU reference."""

from typing import Any


def as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def tiling_key(dtype_name: str) -> int:
    name = str(dtype_name).lower()
    if name == "bf16":
        return 10
    if name == "fp32":
        return 30
    raise ValueError(f"unsupported dtype: {dtype_name}")


def normalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out = dict(spec)
    out["dtype"] = str(spec.get("dtype", "bf16")).lower()
    out["S"] = int(spec["S"])
    out["HV"] = int(spec["HV"])
    n_key = "pre_or_post_num_ranks" if "pre_or_post_num_ranks" in spec else "N"
    out["pre_or_post_num_ranks"] = int(spec[n_key])
    out["rank"] = int(spec["rank"])
    out["forward"] = as_bool(spec.get("forward", True))
    out["state_v_first"] = as_bool(spec.get("state_v_first", False))
    out["ag_hm_noncontiguous"] = as_bool(spec.get("ag_hm_noncontiguous", False))
    out["seed"] = int(spec.get("seed", 20260817))
    out["tiling_key"] = tiling_key(out["dtype"])
    return out


def src_rank(rank: int, n_ranks: int, step: int, forward: bool, world: int) -> int:
    """与 kernel SrcRank 相同。step 是链上的下标 0 .. N-1。"""
    if world == 1 and n_ranks == 1:
        return 0
    if forward:
        return int(rank) - int(n_ranks) + int(step)
    return int(rank) + int(n_ranks) - int(step)


def assert_legal(spec: dict[str, Any]) -> None:
    spec = normalize_spec(spec)
    world, heads, n_ranks, rank = (spec["S"], spec["HV"], spec["pre_or_post_num_ranks"], spec["rank"])
    if not 1 <= world <= 1024:
        raise AssertionError(f"S out of range: {spec}")
    if not 1 <= heads <= 256:
        raise AssertionError(f"HV out of range: {spec}")
    if not 1 <= n_ranks <= world:
        raise AssertionError(f"N out of range: {spec}")
    if not 0 <= rank < world:
        raise AssertionError(f"rank out of range: {spec}")
    unit = world == 1 and n_ranks == 1 and rank == 0
    if not unit:
        if spec["forward"] and rank < n_ranks:
            raise AssertionError(f"forward requires rank >= N: {spec}")
        if (not spec["forward"]) and rank + n_ranks >= world:
            raise AssertionError(f"backward requires rank + N < S: {spec}")
    for step in range(n_ranks):
        src = src_rank(rank, n_ranks, step, spec["forward"], world)
        if not 0 <= src < world:
            raise AssertionError(f"src {src} out of range at step {step}: {spec}")
