"""recurrent_gdn2 的 ATK executor。输入生成、CPU 标杆、run_cpu、run_npu 与 FunctionApi 都放在本算子目录中。"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from _ascendc_common_executor import (
    _case_spec,
    _finite_tuple,
    _int_tensor,
    _marker_device,
    _rand,
    _randn,
    _zeros,
)
from reference_recurrent_gdn2 import ref_recurrent_gdn2


OP_NAME = "recurrent_gdn2"


def _resolve_dtype(name: str, high_precision: bool) -> torch.dtype:
    if high_precision:
        return torch.float64
    return {"bf16": torch.bfloat16, "fp32": torch.float32}.get(name, torch.float32)


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    calc_dtype = torch.float64 if high_precision else torch.bfloat16
    state_name = str(spec.get("state_dtype", "fp32"))
    g_name = str(spec.get("g_dtype", "fp32"))
    bw_name = str(spec.get("bw_dtype", "fp32"))
    state_dtype = _resolve_dtype(state_name, high_precision)
    g_dtype = _resolve_dtype(g_name, high_precision)
    bw_dtype = _resolve_dtype(bw_name, high_precision)

    seed = int(spec.get("seed", 20260817))
    B, T, H, HV, K, V = (int(spec[x]) for x in ("B", "T", "H", "HV", "K", "V"))
    state_v_first = bool(spec.get("state_v_first", False))
    varlen = bool(spec.get("varlen", False))
    mtp_2d = bool(spec.get("mtp_2d", False))
    null_init = bool(spec.get("null_init", False))
    use_l2 = bool(spec.get("use_qk_l2norm_in_kernel", False))
    use_gate = bool(spec.get("use_gate_in_kernel", False))
    use_bw_sig = bool(spec.get("use_bw_sigmoid_in_kernel", False))
    allow_neg = bool(spec.get("allow_neg_eigval", False))
    lower_bound = spec.get("lower_bound", None)

    cu_seqlens = None
    if varlen:
        # Include an empty sequence when B >= 3 to exercise empty-seq skipping
        lens = [T] * B
        if B >= 3:
            lens[1] = 0
        total_t = sum(lens)
        cu_vals = [0]
        for ln in lens:
            cu_vals.append(cu_vals[-1] + ln)
        cu_seqlens = _int_tensor(cu_vals, device, torch.int32)
        q = _randn((total_t, H, K), "bf16", calc_dtype, device, seed + 1)
        k = _randn((total_t, H, K), "bf16", calc_dtype, device, seed + 2)
        v = _randn((total_t, HV, V), "bf16", calc_dtype, device, seed + 3)
        g = _randn((total_t, HV, K), g_name, g_dtype, device, seed + 4)
        b = _rand((total_t, HV, K), bw_name, bw_dtype, device, seed + 5, 0.1, 0.9)
        w = _rand((total_t, HV, V), bw_name, bw_dtype, device, seed + 6, 0.1, 0.9)
    else:
        q = _randn((B, T, H, K), "bf16", calc_dtype, device, seed + 1)
        k = _randn((B, T, H, K), "bf16", calc_dtype, device, seed + 2)
        v = _randn((B, T, HV, V), "bf16", calc_dtype, device, seed + 3)
        g = _randn((B, T, HV, K), g_name, g_dtype, device, seed + 4)
        b = _rand((B, T, HV, K), bw_name, bw_dtype, device, seed + 5, 0.1, 0.9)
        w = _rand((B, T, HV, V), bw_name, bw_dtype, device, seed + 6, 0.1, 0.9)

    ssm_state_indices = None
    num_accepted_tokens = None
    if mtp_2d:
        n_slots = B * T
        ssm_state_indices = _int_tensor(list(range(n_slots)), device, torch.int32).reshape(B, T)
        num_accepted_tokens = _int_tensor([1] * B, device, torch.int32)
    else:
        n_slots = B

    if null_init:
        initial_state = None
    else:
        state_shape = (n_slots, HV, V, K) if state_v_first else (n_slots, HV, K, V)
        initial_state = _zeros(state_shape, state_name, state_dtype, device)

    A_log = _randn((HV,), "fp32", torch.float64 if high_precision else torch.float32, device, seed + 7) if use_gate else None
    dt_bias = _randn((HV, K), "fp32", torch.float64 if high_precision else torch.float32, device, seed + 8) if use_gate else None

    return {
        "q": q, "k": k, "v": v, "g": g, "b": b, "w": w,
        "initial_state": initial_state,
        "cu_seqlens": cu_seqlens,
        "ssm_state_indices": ssm_state_indices,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "num_accepted_tokens": num_accepted_tokens,
        "scale": float(spec.get("scale", 1.0 / math.sqrt(K))),
        "output_final_state": bool(spec.get("output_final_state", True)),
        "inplace_final_state": bool(spec.get("inplace_final_state", False)),
        "use_qk_l2norm_in_kernel": use_l2,
        "use_gate_in_kernel": use_gate,
        "use_bw_sigmoid_in_kernel": use_bw_sig,
        "allow_neg_eigval": allow_neg,
        "lower_bound": lower_bound,
        "state_v_first": state_v_first,
    }


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    """Run the CPU reference at original or fp64 precision."""
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=high_precision)
    return ref_recurrent_gdn2(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["b"], inputs["w"],
        inputs["initial_state"],
        cu_seqlens=inputs["cu_seqlens"],
        ssm_state_indices=inputs["ssm_state_indices"],
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        num_accepted_tokens=inputs["num_accepted_tokens"],
        scale=inputs["scale"],
        output_final_state=inputs["output_final_state"],
        inplace_final_state=inputs["inplace_final_state"],
        use_qk_l2norm_in_kernel=inputs["use_qk_l2norm_in_kernel"],
        use_gate_in_kernel=inputs["use_gate_in_kernel"],
        use_bw_sigmoid_in_kernel=inputs["use_bw_sigmoid_in_kernel"],
        allow_neg_eigval=inputs["allow_neg_eigval"],
        lower_bound=inputs["lower_bound"],
        state_v_first=inputs["state_v_first"],
    )


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    """运行 NPU DUT（含负向 DFX 校验分支）。"""
    inputs = build_inputs(spec, _marker_device(input_data), high_precision=False)
    from fla_npu.ops import ascendc

    neg_kind = spec.get("negative_kind")
    if neg_kind:
        if neg_kind == "invalid_lower_bound":
            inputs["use_gate_in_kernel"] = True
            inputs["lower_bound"] = 1.0
        elif neg_kind == "missing_a_log":
            inputs["use_gate_in_kernel"] = True
            inputs["lower_bound"] = None
            inputs["A_log"] = None
        elif neg_kind == "null_init_inplace":
            inputs["initial_state"] = None
            inputs["inplace_final_state"] = True
        elif neg_kind == "4d_b_gt_1_cu":
            inputs["cu_seqlens"] = _int_tensor([0, 2, 4], _marker_device(input_data), torch.int32)

    return ascendc.npu_recurrent_gdn2(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["b"], inputs["w"],
        initial_state=inputs["initial_state"],
        cu_seqlens=inputs["cu_seqlens"],
        ssm_state_indices=inputs["ssm_state_indices"],
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        num_accepted_tokens=inputs["num_accepted_tokens"],
        scale=inputs["scale"],
        output_final_state=inputs["output_final_state"],
        inplace_final_state=inputs["inplace_final_state"],
        use_qk_l2norm_in_kernel=inputs["use_qk_l2norm_in_kernel"],
        use_gate_in_kernel=inputs["use_gate_in_kernel"],
        use_bw_sigmoid_in_kernel=inputs["use_bw_sigmoid_in_kernel"],
        allow_neg_eigval=inputs["allow_neg_eigval"],
        lower_bound=inputs["lower_bound"],
        state_v_first=inputs["state_v_first"],
    )


@register("executor_recurrent_gdn2")
class FunctionApi(BaseApi):
    """ATK 执行入口。"""

    def __init__(self, task_result: TaskResult):
        super(FunctionApi, self).__init__(task_result)
        self.high_precision = self.device == "cpu"

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        spec = _case_spec(input_data, OP_NAME)
        if self.device in {"npu", "pyaclnn"}:
            outputs = run_npu(spec, input_data)
        elif self.device == "cpu":
            outputs = run_cpu(spec, self.high_precision)
        else:
            raise RuntimeError(f"{OP_NAME} 仅支持 NPU DUT 与 CPU 标杆节点，当前设备：{self.device!r}")
        return _finite_tuple(outputs, golden=self.device == "cpu")
