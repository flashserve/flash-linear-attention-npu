"""recurrent_gdn2 的 ATK 泛化用例生成器。"""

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

OP_NAME = "recurrent_gdn2"
PROFILES = [
    {
        "name": "bsnd_gqa_vfirst_mode0",
        "dtype": "bf16", "state_dtype": "bf16", "g_dtype": "bf16", "bw_dtype": "bf16",
        "B": 2, "T": 8, "H": 2, "HV": 4, "K": 128, "V": 128, "state_v_first": True,
    },
    {
        "name": "bsnd_gqa_kfirst_mode4",
        "dtype": "bf16", "state_dtype": "fp32", "g_dtype": "bf16", "bw_dtype": "bf16",
        "B": 2, "T": 8, "H": 2, "HV": 4, "K": 128, "V": 128, "state_v_first": False,
        "use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": True, "use_bw_sigmoid_in_kernel": True,
    },
    {
        "name": "bsnd_decode_kfirst_mode6_dtbias",
        "dtype": "bf16", "state_dtype": "fp32", "g_dtype": "fp32", "bw_dtype": "bf16",
        "B": 4, "T": 4, "H": 2, "HV": 8, "K": 128, "V": 128, "state_v_first": False,
        "use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": True,
        "use_bw_sigmoid_in_kernel": True, "allow_neg_eigval": True,
    },
    {
        "name": "bsnd_gva_vfirst_mode6_dtbias",
        "dtype": "bf16", "state_dtype": "fp32", "g_dtype": "fp32", "bw_dtype": "bf16",
        "B": 2, "T": 8, "H": 2, "HV": 8, "K": 128, "V": 128, "state_v_first": True,
        "use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": True,
        "use_bw_sigmoid_in_kernel": True, "lower_bound": -5.0,
    },
    {
        "name": "tnd_varlen_empty_mode7",
        "dtype": "bf16", "state_dtype": "fp32", "g_dtype": "fp32", "bw_dtype": "fp32",
        "B": 3, "T": 4, "H": 2, "HV": 4, "K": 128, "V": 128, "state_v_first": False,
        "varlen": True, "use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": True,
    },
    {
        "name": "mtp_2d_3bank_mode7",
        "dtype": "bf16", "state_dtype": "fp32", "g_dtype": "fp32", "bw_dtype": "fp32",
        "B": 2, "T": 4, "H": 2, "HV": 4, "K": 128, "V": 128, "state_v_first": False,
        "mtp_2d": True, "inplace_final_state": True, "use_qk_l2norm_in_kernel": True,
    },
    {
        "name": "null_init_zero_hbm_mode7",
        "dtype": "bf16", "state_dtype": "fp32", "g_dtype": "fp32", "bw_dtype": "fp32",
        "B": 2, "T": 4, "H": 2, "HV": 4, "K": 128, "V": 128, "state_v_first": False,
        "null_init": True, "output_final_state": False, "use_qk_l2norm_in_kernel": True,
    },
]


def _dtype(dtype):
    return {"bf16": "bf16", "fp16": "fp16", "fp32": "fp32"}.get(dtype, "bf16")


def _spec(index):
    profile = deepcopy(PROFILES[index % len(PROFILES)])
    profile.update({"op": OP_NAME, "case_id": index, "seed": 20260817 + index,
                    "route": "ascendc", "soc": "ascend950"})
    return profile


if GENERATOR_REGISTRY is not None:
    @GENERATOR_REGISTRY.register("generator_recurrent_gdn2")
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
