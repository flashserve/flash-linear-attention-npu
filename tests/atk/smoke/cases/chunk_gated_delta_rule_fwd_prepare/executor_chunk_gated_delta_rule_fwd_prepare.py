"""chunk_gated_delta_rule_fwd_prepare 的 ATK executor。

输入生成、CPU 标杆（本目录 scripts/cpu_golden.py 的 cpu_gdn_fwd_l2norm_to_recompute）、
run_cpu、run_npu 和 FunctionApi 都放在本算子目录中。
精度标准为 cv_fused_double_benchmark：CPU 原精度对照与 FP64 golden。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from _ascendc_common_executor import (
    _calc_dtype,
    _case_spec,
    _finite_tuple,
    _marker_device,
    _randn,
)
from cpu_golden import cpu_gdn_fwd_l2norm_to_recompute
from layout import seqlens_to_cu

OP_NAME = "chunk_gated_delta_rule_fwd_prepare"

_SUPPORTED_GATE_DTYPES = ("fp32", "bf16")


def _gate_io_name(spec: dict[str, Any], key: str, default: str = "fp32") -> str:
    name = str(spec.get(key, default)).lower()
    if name not in _SUPPORTED_GATE_DTYPES:
        raise ValueError(
            f"{key}={name!r} is not supported; expected {_SUPPORTED_GATE_DTYPES} "
            "(fp16 is not a legal gate dtype)"
        )
    return name


def _parse_seqlens(spec: dict[str, Any], batch: int, seq_len: int) -> list[int] | None:
    raw = spec.get("seqlens")
    if raw is None or raw == "" or raw == []:
        return None
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip().startswith("[") else [
            int(x) for x in raw.replace(" ", "").split(",") if x
        ]
    seqlens = [int(x) for x in raw]
    if not seqlens or any(n <= 0 for n in seqlens):
        raise ValueError(f"seqlens must be positive ints, got {seqlens!r}")
    if batch != 1:
        raise ValueError(f"varlen requires B=1, got B={batch}")
    if sum(seqlens) != seq_len:
        raise ValueError(f"sum(seqlens)={sum(seqlens)} != T={seq_len}")
    return seqlens


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    if dtype_name != "bf16":
        raise ValueError(f"q/k/v dtype must be bf16, got {dtype_name!r} (fp16 unsupported)")
    calc_dtype = _calc_dtype(dtype_name, high_precision)
    seed = int(spec.get("seed", 20260817))
    B, HK, HV, T, K, V = (int(spec[x]) for x in ("B", "HK", "HV", "T", "K", "V"))
    chunk_size = int(spec.get("chunk_size", 64))
    g_name = _gate_io_name(spec, "g_dtype")
    beta_name = _gate_io_name(spec, "beta_dtype")
    if g_name != beta_name:
        raise ValueError(f"g/beta dtype must match, got g={g_name} beta={beta_name}")
    g_calc = _calc_dtype(g_name, high_precision)
    beta_calc = _calc_dtype(beta_name, high_precision)
    seqlens = _parse_seqlens(spec, B, T)
    cu = None if seqlens is None else seqlens_to_cu(seqlens, device=device, dtype=torch.int64)
    q = _randn((B, HK, T, K), dtype_name, calc_dtype, device, seed + 1)
    k = _randn((B, HK, T, K), dtype_name, calc_dtype, device, seed + 2)
    if not bool(spec.get("use_qk_l2norm_in_kernel", True)):
        q = torch.nn.functional.normalize(q.float(), p=2, dim=-1).to(q.dtype)
        k = torch.nn.functional.normalize(k.float(), p=2, dim=-1).to(k.dtype)
    use_gate = bool(spec.get("use_gate_in_kernel", False))
    a_log = dt_bias = None
    if use_gate:
        alog_name = _gate_io_name(spec, "a_log_dtype")
        dt_name = _gate_io_name(spec, "dt_bias_dtype")
        if alog_name != g_name or dt_name != g_name:
            raise ValueError(
                f"a_log/dt_bias dtype must match g/beta, got "
                f"g={g_name} a_log={alog_name} dt_bias={dt_name}"
            )
        a_log = _randn((HV,), alog_name, _calc_dtype(alog_name, high_precision), device, seed + 6, 0.1)
        dt_bias = _randn((HV,), dt_name, _calc_dtype(dt_name, high_precision), device, seed + 7, 0.1)
    return {
        "q": q,
        "k": k,
        "v": _randn((B, HV, T, V), dtype_name, calc_dtype, device, seed + 3),
        "g": _randn((B, HV, T), g_name, g_calc, device, seed + 4, 0.2),
        "beta": _randn((B, HV, T), beta_name, beta_calc, device, seed + 5, 0.5),
        "chunk_size": chunk_size,
        "use_qk_l2norm_in_kernel": bool(spec.get("use_qk_l2norm_in_kernel", True)),
        "use_gate_in_kernel": use_gate,
        "use_beta_sigmoid_in_kernel": bool(spec.get("use_beta_sigmoid_in_kernel", True)),
        "allow_neg_eigval": bool(spec.get("allow_neg_eigval", False)),
        "use_exp2": bool(spec.get("use_exp2", True)),
        "output_a": bool(spec.get("output_a", True)),
        "a_log": a_log,
        "dt_bias": dt_bias,
        "cu_seqlens": cu,
    }


def _forward_ref(inputs: dict[str, Any]):
    ref = cpu_gdn_fwd_l2norm_to_recompute(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["beta"],
        chunk_size=int(inputs["chunk_size"]),
        use_qk_l2norm_in_kernel=inputs["use_qk_l2norm_in_kernel"],
        use_gate_in_kernel=inputs["use_gate_in_kernel"],
        use_beta_sigmoid_in_kernel=inputs["use_beta_sigmoid_in_kernel"],
        allow_neg_eigval=inputs["allow_neg_eigval"],
        a_log=inputs.get("a_log"),
        dt_bias=inputs.get("dt_bias"),
        cu_seqlens=inputs.get("cu_seqlens"),
        layout="bnsd",
        use_exp2=inputs.get("use_exp2", True),
    )
    return (
        ref.q,
        ref.k,
        ref.q_rstd,
        ref.k_rstd,
        ref.beta,
        ref.g,
        ref.w,
        ref.u,
        ref.a,
    )


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=False)
    if high_precision:
        inputs = {name: value.double() if torch.is_tensor(value) and value.is_floating_point() else value
                  for name, value in inputs.items()}
    outputs = _forward_ref(inputs)
    if not high_precision:
        # Public output ABI: hats/W/U/A are BF16; rstd/beta/cumsum are FP32.
        dtypes = (inputs["q"].dtype, inputs["k"].dtype, torch.float32,
                  torch.float32, torch.float32, torch.float32,
                  inputs["k"].dtype, inputs["v"].dtype, inputs["k"].dtype)
        outputs = tuple(None if value is None else value.to(dtype)
                        for value, dtype in zip(outputs, dtypes))
    if not bool(spec.get("output_a", True)):
        outputs = outputs[:-1] + (None,)
    return outputs


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    inputs = build_inputs(spec, _marker_device(input_data), high_precision=False)
    from fla_npu.ops import ascendc

    os.environ["TBE_PARALLEL_COMPILE_ENABLE"] = "0"
    os.environ["PARALLEL_COMPILE"] = "0"
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)

    outputs = ascendc.chunk_gated_delta_rule_fwd_prepare(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["beta"],
        chunk_size=inputs["chunk_size"],
        use_qk_l2norm_in_kernel=inputs["use_qk_l2norm_in_kernel"],
        use_gate_in_kernel=inputs["use_gate_in_kernel"],
        use_beta_sigmoid_in_kernel=inputs["use_beta_sigmoid_in_kernel"],
        allow_neg_eigval=inputs["allow_neg_eigval"],
        use_exp2=inputs["use_exp2"],
        output_a=inputs.get("output_a", True),
        a_log=inputs.get("a_log"),
        dt_bias=inputs.get("dt_bias"),
        cu_seqlens=inputs.get("cu_seqlens"),
    )
    torch.npu.synchronize()
    # Keep outputs on the DUT device for the smoke runner contract.
    outputs = tuple(None if t is None else t.detach() for t in outputs)
    if not inputs.get("output_a", True):
        outputs = outputs[:-1] + (None,)
    return outputs


@register("executor_chunk_gated_delta_rule_fwd_prepare")
class FunctionApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionApi, self).__init__(task_result)
        self.task_result = task_result
        self.is_benchmark_task = bool(getattr(task_result, "is_benchmark_task", False))
        self.high_precision = self.device == "cpu" and self.is_benchmark_task

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # ATK 26.11.11 omits non_param inputs from the runtime kwargs.
        spec = _case_spec(input_data, OP_NAME, self.task_result.case_config)
        if self.device in {"npu", "pyaclnn"}:
            outputs = run_npu(spec, input_data)
        elif self.device == "cpu":
            outputs = run_cpu(spec, high_precision=self.high_precision)
        else:
            raise RuntimeError(f"{OP_NAME} 仅支持 NPU DUT 与 CPU 标杆节点，当前设备：{self.device!r}")
        return _finite_tuple(outputs)
