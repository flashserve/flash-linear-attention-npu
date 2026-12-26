"""chunk_gdn_bwd_intra 的 ATK executor。"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch






"""AscendC ATK 基础公共工具。

本文件只保留各算子 executor 共用的轻量工具函数。具体输入构造、CPU 标杆、
run_cpu、run_npu 和 FunctionApi 均放在各算子自己的 ATK 目录中。
"""



import json
from typing import Any, Tuple

import torch

try:
    import numpy as np

    # ATK 读取 numpy 标量序列化输入时需要把这些类型加入 PyTorch 安全列表。
    torch.serialization.add_safe_globals(
        [
            np.core.multiarray.scalar,
            np.dtype,
            type(np.dtype(np.float32)),
            type(np.dtype(np.float64)),
            type(np.dtype(np.int32)),
            type(np.dtype(np.int64)),
        ]
    )
except (AttributeError, ImportError):
    pass


_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp64": torch.float64,
}
_RCP_LN2 = 1.4426950408889634


def _to_python(value: Any) -> Any:
    """把 ATK 传入的 Tensor/bytes 标量转成普通 Python 对象。"""
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _case_spec(input_data, op_name: str) -> dict[str, Any]:
    """读取 case_spec；若用例未显式提供，则从 attr 输入兜底组装。"""
    raw = _to_python(input_data.kwargs.get("case_spec"))
    if raw:
        if isinstance(raw, str):
            spec = json.loads(raw)
        elif isinstance(raw, dict):
            spec = raw
        else:
            raise TypeError(f"case_spec 类型不支持：{type(raw)!r}")
    else:
        spec = {
            key: _to_python(value)
            for key, value in input_data.kwargs.items()
            if not isinstance(value, torch.Tensor)
        }
    spec.setdefault("op", op_name)
    spec.setdefault("dtype", "bf16")
    return spec


def _marker_device(input_data) -> torch.device:
    """取 ATK marker tensor 所在设备，用于在 NPU 节点上构造真实输入。"""
    for value in input_data.kwargs.values():
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cpu")


def _orig_dtype(name: str) -> torch.dtype:
    """把 case_spec 中的 dtype 名称转成 torch dtype。"""
    return _DTYPE_MAP.get(str(name).lower(), torch.bfloat16)


def _calc_dtype(name: str, high_precision: bool) -> torch.dtype:
    """CPU 高精度标杆使用 fp64，其余路径使用用例声明的原始精度。"""
    if high_precision:
        return torch.float64
    return _orig_dtype(name)


def _randn(shape, dtype_name: str, calc_dtype: torch.dtype, device: torch.device, seed: int, scale: float = 0.05):
    """生成确定性正态分布输入；先量化到原始 dtype，再转到计算 dtype。"""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    data = torch.randn(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32) * float(scale)
    return data.to(_orig_dtype(dtype_name)).to(calc_dtype).to(device)


def _rand(shape, dtype_name: str, calc_dtype: torch.dtype, device: torch.device, seed: int, low: float = 0.05, high: float = 0.95):
    """生成确定性均匀分布输入；常用于 beta 这类正值参数。"""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    data = torch.rand(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32)
    data = data * (float(high) - float(low)) + float(low)
    return data.to(_orig_dtype(dtype_name)).to(calc_dtype).to(device)


def _zeros(shape, dtype_name: str, calc_dtype: torch.dtype, device: torch.device):
    """生成指定 dtype/device 的零张量。"""
    data = torch.zeros(tuple(int(x) for x in shape), dtype=calc_dtype, device=device)
    return data.to(_orig_dtype(dtype_name)).to(calc_dtype)


def _gate(shape, calc_dtype: torch.dtype, device: torch.device, seed: int):
    """生成沿 T 维单调递减的 GDN gate，避免 exp 溢出。"""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    data = torch.rand(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32) * 0.01 + 0.001
    data = -torch.cumsum(data, dim=-1)
    return data.to(calc_dtype).to(device)


def _kda_gate(shape, dtype_name: str, calc_dtype: torch.dtype, device: torch.device, seed: int):
    """生成 KDA gate，沿 token 维做 chunk 前的稳定递减。"""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    data = torch.rand(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32) * 0.01 + 0.001
    data = -torch.cumsum(data, dim=-2)
    return data.to(_orig_dtype(dtype_name)).to(calc_dtype).to(device)


def _int_tensor(values, device: torch.device, dtype=torch.int64):
    """生成与输入同设备的整型元数据 Tensor。"""
    return torch.tensor(values, dtype=dtype, device=device)


def _chunks(total: int, chunk_size: int):
    """按 chunk_size 生成左闭右开的 token 范围。"""
    total = int(total)
    chunk_size = int(chunk_size)
    for start in range(0, total, chunk_size):
        yield start, min(start + chunk_size, total)


def _num_chunks(total: int, chunk_size: int) -> int:
    """计算定长场景的 chunk 数。"""
    return (int(total) + int(chunk_size) - 1) // int(chunk_size)


def _finite_tuple(outputs, *, golden: bool = False) -> Tuple[torch.Tensor, ...]:
    """过滤 None 输出，规范 golden dtype，并检查浮点输出是否有限。"""
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    visible = []
    for output in outputs:
        if output is None or not isinstance(output, torch.Tensor):
            continue
        check = output.detach()
        if check.is_floating_point() and not torch.isfinite(check.float()).all().item():
            raise RuntimeError("输出包含 NaN 或 Inf")
        if golden and output.dtype == torch.float64:
            output = output.to(torch.float32)
        elif golden and output.dtype == torch.complex128:
            output = output.to(torch.complex64)
        visible.append(output)
    return tuple(visible)

OP_NAME = "chunk_gdn_bwd_intra"
QK_DO_INPUT_STD = 0.20


def _param_dtype(name: str, high_precision: bool) -> torch.dtype:
    return torch.float64 if high_precision else _orig_dtype(name)


def _build_gate(
    shape: tuple[int, ...],
    dtype_name: str,
    device: torch.device,
    seed: int,
    high_precision: bool,
) -> torch.Tensor:
    data = _gate(shape, torch.float32, torch.device("cpu"), seed)
    return data.to(_orig_dtype(dtype_name)).to(_param_dtype(dtype_name, high_precision)).to(device)


def _canonical_chunk_indices(
    cu_seqlens: tuple[int, ...] | None,
    chunk_size: int,
) -> tuple[int, ...] | None:
    if cu_seqlens is None:
        return None
    indices = []
    for seq, (begin, end) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        for local_chunk in range((end - begin + chunk_size - 1) // chunk_size):
            indices.extend((seq, local_chunk))
    return tuple(indices)


def _work_chunks(inputs: dict[str, Any]):
    """Yield the physical BNSD span for every fixed or varlen chunk."""

    q = inputs["q"]
    chunk_size = int(inputs["chunk_size"])
    cu_seqlens = inputs["cu_seqlens"]
    if cu_seqlens is None:
        for batch in range(q.shape[0]):
            for start, end in _chunks(q.shape[2], chunk_size):
                yield batch, start, end
        return
    for seq, local_chunk in zip(
        inputs["chunk_indices"][::2], inputs["chunk_indices"][1::2]
    ):
        start = cu_seqlens[seq] + local_chunk * chunk_size
        end = min(start + chunk_size, cu_seqlens[seq + 1])
        if start < end:
            yield 0, start, end


def build_inputs(
    spec: dict[str, Any],
    device: torch.device,
    high_precision: bool = False,
) -> dict[str, Any]:
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    g_dtype = str(spec.get("g_dtype", "fp32")).lower()
    beta_dtype = str(spec.get("beta_dtype", "fp32")).lower()
    calc_dtype = _calc_dtype(dtype_name, high_precision)
    seed = int(spec.get("seed", 20260904))
    B, HK, HV, T, K, V = (
        int(spec[name]) for name in ("B", "HK", "HV", "T", "K", "V")
    )
    chunk_size = int(spec["chunk_size"])
    raw_cu_seqlens = spec.get("cu_seqlens")
    cu_seqlens = (
        None
        if raw_cu_seqlens is None
        else tuple(int(value) for value in raw_cu_seqlens)
    )
    chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    return {
        "q": _randn(
            (B, HK, T, K), dtype_name, calc_dtype, device, seed + 1, QK_DO_INPUT_STD
        ),
        "k": _randn(
            (B, HK, T, K), dtype_name, calc_dtype, device, seed + 2, QK_DO_INPUT_STD
        ),
        "v": _randn((B, HV, T, V), dtype_name, calc_dtype, device, seed + 3),
        "g": _build_gate((B, HV, T), g_dtype, device, seed + 4, high_precision),
        "beta": _rand(
            (B, HV, T),
            beta_dtype,
            _param_dtype(beta_dtype, high_precision),
            device,
            seed + 5,
            0.1,
            0.9,
        ),
        "A": _randn((B, HV, T, chunk_size), dtype_name, calc_dtype, device, seed + 6),
        "d_o": _randn(
            (B, HV, T, V), dtype_name, calc_dtype, device, seed + 7, QK_DO_INPUT_STD
        ),
        "scale": float(spec.get("scale", 1.0 / math.sqrt(K))),
        "chunk_size": chunk_size,
        "use_exp2": bool(spec.get("use_exp2", True)),
        "main_dtype": _orig_dtype(dtype_name),
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
    }


def _compute_intermediates(inputs: dict[str, Any]):
    q, k, a = inputs["q"], inputs["k"], inputs["A"]
    g, beta = inputs["g"], inputs["beta"]
    B, HK, T, _ = q.shape
    HV = inputs["v"].shape[1]
    chunk_size = int(inputs["chunk_size"])
    calc = torch.float64 if q.dtype == torch.float64 else torch.float32
    outputs = [
        torch.zeros((B, HV, T, chunk_size), dtype=calc, device=q.device)
        for _ in range(3)
    ]
    gate = torch.exp2 if inputs["use_exp2"] else torch.exp
    group = HV // HK
    for b, start, end in _work_chunks(inputs):
        for hv in range(HV):
            hk = hv // group
            length = end - start
            g_chunk = g[b, hv, start:end].to(calc)
            beta_chunk = beta[b, hv, start:end].to(calc)
            a_chunk = a[b, hv, start:end, :length].to(calc)
            bg = beta_chunk * gate(g_chunk)
            outputs[0][b, hv, start:end, :length] = a_chunk * bg.unsqueeze(0)
            outputs[1][b, hv, start:end, :length] = (
                a_chunk * beta_chunk.unsqueeze(0)
            )

            score = k[b, hk, start:end].to(calc) @ q[b, hk, start:end].to(calc).t()
            delta = g_chunk.unsqueeze(0) - g_chunk.unsqueeze(1)
            valid = torch.triu(
                torch.ones((length, length), dtype=torch.bool, device=q.device)
            )
            gate_delta = torch.zeros_like(delta)
            gate_delta[valid] = gate(delta[valid])
            outputs[2][b, hv, start:end, :length] = (
                float(inputs["scale"]) * score * gate_delta
            )
    return tuple(outputs)


def _cpu_ref(inputs: dict[str, Any], *, quantize_workspace: bool = True):
    """CPU reference; optionally model the device's main-dtype workspace writes."""
    q, k, v, d_o = inputs["q"], inputs["k"], inputs["v"], inputs["d_o"]
    B, HK, T, _ = q.shape
    HV = v.shape[1]
    chunk_size = int(inputs["chunk_size"])
    calc = torch.float64 if q.dtype == torch.float64 else torch.float32
    main_dtype = inputs["main_dtype"]
    a_bg_all, a_beta_all, d_all = _compute_intermediates(inputs)
    outputs = [torch.zeros_like(v, dtype=calc) for _ in range(3)]
    group = HV // HK
    for b, start, end in _work_chunks(inputs):
        for hv in range(HV):
            hk = hv // group
            length = end - start
            a_bg = a_bg_all[b, hv, start:end, :length]
            a_beta = a_beta_all[b, hv, start:end, :length]
            d_local = d_all[b, hv, start:end, :length]
            if quantize_workspace:
                # Stage 1 writes main dtype workspace before the three Cube MMADs.
                a_bg = a_bg.to(main_dtype).to(calc)
                a_beta = a_beta.to(main_dtype).to(calc)
                d_local = d_local.to(main_dtype).to(calc)
            outputs[0][b, hv, start:end] = (
                a_bg @ k[b, hk, start:end].to(calc)
            )
            outputs[1][b, hv, start:end] = (
                a_beta @ v[b, hv, start:end].to(calc)
            )
            outputs[2][b, hv, start:end] = (
                d_local @ d_o[b, hv, start:end].to(calc)
            )
    return tuple(outputs)


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=high_precision)
    outputs = _cpu_ref(inputs)
    if high_precision:
        # 普通 CPU golden 保留设备输出的主 dtype；独立无量化 FP64
        # 数学标杆由 run_cpu_benchmark 提供，不经过这里的输出转换。
        main_dtype = inputs["main_dtype"]
        outputs = tuple(output.to(main_dtype) for output in outputs)
    return outputs


def run_cpu_benchmark(spec: dict[str, Any]):
    """FP64 mathematical benchmark without workspace or output quantization.

    Inputs still originate from the same main/auxiliary-dtype samples as the DUT.
    Only FunctionApi.cpu_benchmark normalizes the FP64 outputs to FP32 for ATK.
    This is separate from run_cpu's device-matching quantized workspace reference.
    """
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=True)
    return _cpu_ref(inputs, quantize_workspace=False)


