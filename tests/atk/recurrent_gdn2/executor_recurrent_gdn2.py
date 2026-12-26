"""recurrent_gdn2 的 ATK executor。输入生成、CPU 标杆、run_cpu、run_npu 与 FunctionApi 都放在本算子目录中。"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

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


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    calc_dtype = torch.float64 if high_precision else torch.bfloat16
    state_dtype = torch.float64 if high_precision else torch.float32
    gate_dtype = torch.float64 if high_precision else torch.float32
    seed = int(spec.get("seed", 20260817))
    B, T, H, HV, K, V = (int(spec[x]) for x in ("B", "T", "H", "HV", "K", "V"))
    state_v_first = bool(spec.get("state_v_first", False))
    state_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
    varlen = bool(spec.get("varlen", False))
    cu_seqlens = None
    if varlen:
        cu_seqlens = _int_tensor([i * T for i in range(B + 1)], device, torch.int64)
    return {
        "q": _randn((B, T, H, K), "bf16", calc_dtype, device, seed + 1),
        "k": _randn((B, T, H, K), "bf16", calc_dtype, device, seed + 2),
        "v": _randn((B, T, HV, V), "bf16", calc_dtype, device, seed + 3),
        "g": _randn((B, T, HV, K), "fp32", gate_dtype, device, seed + 4),
        "b": _rand((B, T, HV, K), "fp32", gate_dtype, device, seed + 5, 0.1, 0.9),
        "w": _rand((B, T, HV, V), "fp32", gate_dtype, device, seed + 6, 0.1, 0.9),
        "initial_state": _zeros(state_shape, "fp32", state_dtype, device),
        "cu_seqlens": cu_seqlens,
        "scale": float(spec.get("scale", 1.0 / math.sqrt(K))),
        "state_v_first": state_v_first,
    }


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    """Run the CPU reference at original or fp64 precision."""
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=high_precision)
    return ref_recurrent_gdn2(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["b"], inputs["w"],
        inputs["initial_state"],
        cu_seqlens=inputs["cu_seqlens"],
        scale=inputs["scale"],
        output_final_state=True,
        inplace_final_state=False,
        state_v_first=inputs["state_v_first"],
    )


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    """运行 NPU DUT。"""
    inputs = build_inputs(spec, _marker_device(input_data), high_precision=False)
    from fla_npu.ops import ascendc

    return ascendc.npu_recurrent_gdn2(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["b"], inputs["w"],
        initial_state=inputs["initial_state"],
        cu_seqlens=inputs["cu_seqlens"],
        scale=inputs["scale"],
        output_final_state=True,
        inplace_final_state=False,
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
