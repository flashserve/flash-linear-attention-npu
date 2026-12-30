"""chunk_gated_delta_rule_fwd_h 的 ATK 泛化用例生成器。

tiling key 只有 V：V128/V256（与 dtype 无关）。
- atk_chunk_gated_delta_rule_fwd_h.json：200 条精度用例，覆盖 V128/V256 x bf16/fp16，
  每条组合各含 1 条变长（共 4 条变长，B=1 + cu_seqlens/chunk_indices），其余 196 条定长。
- atk_chunk_gated_delta_rule_fwd_h_mss.json：每 key 1 条定长（T=512，V128/V256），用于确定性/内存检测。

取值空间由 chunk_gated_delta_rule_fwd_h.yaml 的 valid/invalid 声明；本文件把该空间冻结为
确定性子集（frozen_by_gen），case_spec 足额写入每个字段。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise
    CaseGenerator = None
    GENERATOR_REGISTRY = None
    CaseConfig = None

OP_NAME = "chunk_gated_delta_rule_fwd_h"
SOC = "ascend950"
ROUTE = "ascendc"
K_DIM = 128
SEED0 = 20260817

STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
        }
    },
    "perf": "not_key",
}
MSS_STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
        }
    },
    "perf": "not_key",
    "mem": 1.1,
}

# 4 个组合：V128/V256 x bf16/fp16。
COMBOS = [(d, v) for v in (128, 256) for d in ("bf16", "fp16")]
VARLEN_T = [512, 1024, 2048, 4096]


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _split_cu(total: int, n_seqs: int, seed: int):
    total = int(total)
    n = max(1, min(int(n_seqs), total))
    if n <= 1:
        return [0, total]
    rng = random.Random(int(seed))
    cuts = sorted(rng.sample(range(1, total), n - 1))
    return [0, *cuts, total]


def _shape_pool() -> list[tuple]:
    head_cfgs = [
        (4, 4), (4, 32), (8, 8), (8, 32), (16, 16), (16, 32), (32, 32),
        (4, 8), (8, 16), (16, 8), (32, 16), (4, 16), (8, 4), (16, 4), (32, 8), (64, 4),
    ]
    ts = [512, 640, 1024, 2048, 3584, 4096, 8192, 16384]
    pool = []
    for b in (1, 8, 16, 32):
        for (hk, hv) in head_cfgs:
            for t in ts:
                for v in (128, 256):
                    cs = 64 if v == 128 else 128
                    pool.append((b, hk, hv, t, v, cs))
                    if len(pool) >= 64:
                        return pool
    return pool


def _key_label(combo):
    d, v = combo
    return f"{d}_V{v}"


def _base_spec(seed, case_id, combo, *, B, HK, HV, T, V, chunk_size, cu=None):
    d, v = combo
    spec = {
        "name": _key_label(combo),
        "dtype": d,
        "B": B,
        "HK": HK,
        "HV": HV,
        "T": T,
        "K": K_DIM,
        "V": V,
        "chunk_size": chunk_size,
        "op": OP_NAME,
        "case_id": case_id,
        "seed": seed,
        "route": ROUTE,
        "soc": SOC,
    }
    if cu is not None:
        spec["cu_seqlens"] = cu
    return spec


def build_profiles() -> list[dict]:
    profiles = []
    seed = SEED0
    case_id = 0

    for idx, combo in enumerate(COMBOS):
        d, v = combo
        hk, hv = (4, 4) if v == 128 else (16, 32)
        t_total = VARLEN_T[idx % len(VARLEN_T)]
        cs = 64 if v == 128 else 128
        cu = _split_cu(t_total, (2 + idx % 2), seed + idx)
        profiles.append(_base_spec(seed, case_id, combo, B=1, HK=hk, HV=hv, T=t_total,
                                   V=v, chunk_size=cs, cu=cu))
        case_id += 1

    pool = _shape_pool()
    for i in range(196):
        b, hk, hv, t, v, cs = pool[i % len(pool)]
        combo = COMBOS[(i * 5) % 4]
        profiles.append(_base_spec(seed, case_id, combo, B=b, HK=hk, HV=hv, T=t,
                                   V=v, chunk_size=cs))
        case_id += 1
    return profiles


def build_mss() -> list[dict]:
    seed = SEED0 + 10000
    mss = []
    for idx, v in enumerate((128, 256)):
        hk, hv = (4, 4) if v == 128 else (16, 32)
        mss.append(_base_spec(seed, idx, ("bf16", v), B=1, HK=hk, HV=hv, T=512,
                              V=v, chunk_size=64))
    return mss


def _input(name: str, dtype: str, value, *, input_type: str = "attr", shape=None) -> dict:
    return {
        "name": name,
        "type": input_type,
        "required": True,
        "dtype": dtype,
        "shape": shape,
        "range_values": value,
        "backward": False,
    }


def _case_payload(case_id: int, spec: dict, *, standard, api_type=None) -> dict:
    marker_dtype = spec["dtype"]
    inputs = [
        _input("low_precision_marker", marker_dtype, [0, 0], input_type="tensor", shape=[1]),
        _input("fp32_marker", "fp32", [0, 0], input_type="tensor", shape=[1]),
        _input("case_spec", "non_param", json.dumps(spec, ensure_ascii=False, separators=(",", ":"))),
        _input("dtype", "string", spec["dtype"]),
        _input("B", "int", spec["B"]),
        _input("HK", "int", spec["HK"]),
        _input("HV", "int", spec["HV"]),
        _input("T", "int", spec["T"]),
        _input("K", "int", spec["K"]),
        _input("V", "int", spec["V"]),
        _input("chunk_size", "int", spec["chunk_size"]),
        _input("soc", "string", spec["soc"]),
        _input("route", "string", spec["route"]),
    ]
    return {
        "id": case_id,
        "default_seed": spec["seed"],
        "name": f"{OP_NAME}_{case_id:04d}_{spec.get('name', 'case')}",
        "aclnn_name": "ChunkGatedDeltaRuleFwdH",
        "version": "v2.1",
        "api": "pytorch",
        "api_type": api_type or f"executor_{OP_NAME}",
        "expected_error_msg": None,
        "backward": False,
        "standard": standard,
        "outputs": None,
        "inputs": inputs,
        "save_name": OP_NAME,
    }


def _emit(profiles, standard, out_json, out_mss, mss_profiles):
    payloads = [_case_payload(case_id, spec, standard=standard) for case_id, spec in enumerate(profiles)]
    Path(out_json).write_text(json.dumps(payloads, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mss_payloads = [_case_payload(case_id, spec, standard=MSS_STANDARD) for case_id, spec in enumerate(mss_profiles)]
    Path(out_mss).write_text(json.dumps(mss_payloads, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sum(1 for s in profiles if s.get("cu_seqlens"))


def build_cases() -> list[CaseConfig]:
    if CaseConfig is None:
        raise RuntimeError("ATK and PyTorch are required to instantiate CaseConfig objects.")
    return [CaseConfig(**_case_payload(case_id, spec, standard=STANDARD)) for case_id, spec in enumerate(build_profiles())]


if GENERATOR_REGISTRY is not None:
    @GENERATOR_REGISTRY.register("generator_chunk_gated_delta_rule_fwd_h")
    class Generator(CaseGenerator):
        def __init__(self, config):
            super().__init__(config)
            self.cases = build_cases()
            self.length = len(self.cases)
            self.index = 0

        def generate(self) -> CaseConfig:
            case = self.cases[self.index]
            self.index += 1
            return case


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize the frozen chunk_gated_delta_rule_fwd_h ATK matrix.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mss", type=Path, default=Path(__file__).with_name(f"atk_{OP_NAME}_mss.json"))
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--smoke-arch", choices=("arch35",),
                        help="Generate the arch35 CI groups for this operator.")
    parser.add_argument("--retired-only", action="store_true", help="Regenerate the previously excluded smoke cases.")
    args = parser.parse_args()
    if args.retired_only and not args.smoke_arch:
        parser.error("--retired-only requires --smoke-arch")
    if args.smoke_arch and args.output is None:
        parser.error("--smoke-arch requires --output")
    output = args.output or Path(__file__).with_name(f"atk_{OP_NAME}.json")
    if args.smoke_arch:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from smoke_manifest import write_manifest
        from smoke_profiles import build_smoke_groups

        write_manifest(output, build_smoke_groups(MSS_STANDARD, retired_only=args.retired_only))
        return

    profiles = build_profiles()
    mss_profiles = build_mss()
    n_varlen = _emit(profiles, STANDARD, output, args.mss, mss_profiles)
    if args.summary:
        covered = {(s["dtype"], s["V"]) for s in profiles}
        vox = sorted({(s["dtype"], s["V"]) for s in profiles if s.get("cu_seqlens")})
        print(f"total={len(profiles)} accuracy={len(profiles)} varlen={n_varlen} combos={len(covered)}/4")
        print("varlen_set=" + json.dumps([list(k) for k in vox], separators=(",", ":")))


if __name__ == "__main__":
    main()
