"""chunk_kda_bwd_recompute 的 ATK 泛化用例生成器。"""

from __future__ import annotations

import json
from copy import deepcopy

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

OP_NAME = "chunk_kda_bwd_recompute"
PROFILES = [
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 1, 'HV': 1, 'T': 16, 'chunk_size': 64, 'name': 'c64_bf16_leftover'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 2, 'HV': 4, 'T': 512, 'chunk_size': 64, 'name': 'c64_gqa_r2_t512'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'fp32', 'beta_dtype': 'fp32', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 2, 'HV': 4, 'T': 512, 'chunk_size': 64, 'name': 'c64_gfp32_bfp32'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'fp32', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 2, 'HV': 4, 'T': 512, 'chunk_size': 64, 'name': 'c64_gfp32_bbf16'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'fp32', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 2, 'HV': 4, 'T': 512, 'chunk_size': 64, 'name': 'c64_gbf16_bfp32'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': False, 'lower_bound': -5.0, 'B': 1, 'HK': 2, 'HV': 4, 'T': 512, 'chunk_size': 64, 'name': 'c64_no_dt_bias'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': False, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 64, 'name': 'c64_exp_natural'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': False, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 64, 'name': 'c64_no_gate'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 8, 'T': 1000, 'chunk_size': 64, 'name': 'c64_tail_t1000'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 2, 'HV': 16, 'T': 512, 'chunk_size': 64, 'name': 'c64_gqa_r8'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 32, 'name': 'c32_basic'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 1, 'HV': 1, 'T': 256, 'chunk_size': 32, 'name': 'c32_hv1_t256'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 1000, 'chunk_size': 32, 'name': 'c32_tail_t1000'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 8, 'HV': 8, 'T': 1025, 'chunk_size': 32, 'name': 'c32_tail_t1025'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 2, 'HK': 4, 'HV': 8, 'T': 257, 'chunk_size': 32, 'name': 'c32_b2_tail'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'fp32', 'beta_dtype': 'fp32', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 32, 'name': 'c32_gfp32_bfp32'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'fp32', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 32, 'name': 'c32_gfp32_bbf16'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'fp32', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 32, 'name': 'c32_gbf16_bfp32'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 8, 'T': 512, 'chunk_size': 32, 'name': 'c32_gqa_r2_t512'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 16, 'T': 512, 'chunk_size': 32, 'name': 'c32_gqa_r4'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 32, 'T': 1024, 'chunk_size': 32, 'name': 'c32_gqa_r8'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 16, 'HV': 96, 'T': 1024, 'chunk_size': 32, 'name': 'c32_gqa_model'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 3, 'HV': 3, 'T': 256, 'chunk_size': 32, 'name': 'c32_hv3_t256'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 8, 'HV': 16, 'T': 2048, 'chunk_size': 32, 'name': 'c32_wrap_tasks'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': False, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 32, 'name': 'c32_no_dt_bias'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': False, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 32, 'name': 'c32_exp_natural'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': False, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -5.0, 'B': 1, 'HK': 4, 'HV': 4, 'T': 256, 'chunk_size': 32, 'name': 'c32_no_gate'},
    {'dtype': 'bf16', 'K': 128, 'V': 128, 'g_dtype': 'bf16', 'beta_dtype': 'bf16', 'use_gate': True, 'use_exp2': True, 'has_dt_bias': True, 'lower_bound': -1.0, 'B': 1, 'HK': 4, 'HV': 8, 'T': 256, 'chunk_size': 32, 'name': 'c32_lb_neg1'},
]


def _dtype(dtype):
    return {"bf16": "bf16", "fp16": "fp16", "fp32": "fp32"}.get(dtype, "bf16")


def _spec(index):
    profile = deepcopy(PROFILES[index % len(PROFILES)])
    if str(profile.get("dtype", "bf16")).lower() == "fp16":
        profile["dtype"] = "bf16"
        profile["name"] = str(profile.get("name", "fp16_small")).replace("fp16", "bf16")
    profile.update(
        {
            "op": OP_NAME,
            "case_id": index,
            "seed": 20260817 + index,
            "route": "ascendc",
            "soc": "ascend950",
        }
    )
    return profile


if GENERATOR_REGISTRY is not None:

    @GENERATOR_REGISTRY.register("generator_chunk_kda_bwd_recompute")
    class Generator(CaseGenerator):
        def __init__(self, config):
            super().__init__(config)

        def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
            index = max(int(self.index) - 1, 0)
            spec = _spec(index)
            case_config.id = index
            case_config.default_seed = spec["seed"]
            case_config.name = f"{OP_NAME}_{index:04d}_{spec.get('name', 'case')}"
            for item in case_config.inputs:
                cfg = item[0] if isinstance(item, list) else item
                if cfg.name == "low_precision_marker":
                    cfg.dtype = _dtype(spec.get("dtype", "bf16"))
                elif cfg.name == "case_spec":
                    cfg.range_values = json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
                elif cfg.name in spec:
                    cfg.range_values = spec[cfg.name]
            return case_config
