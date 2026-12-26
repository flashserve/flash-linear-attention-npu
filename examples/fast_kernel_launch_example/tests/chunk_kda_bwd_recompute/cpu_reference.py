"""chunk_kda_bwd_recompute 的 ATK executor。

输入生成、CPU 标杆、run_cpu、run_npu 和 FunctionApi 都放在本算子目录中。
CPU 标杆对齐 kda_gate_wu_fusion_golden.fused_cpu：safe-gate + chunk cumsum + GQA 展开 + A @ kbg/vb。
"""

from __future__ import annotations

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

OP_NAME = "chunk_kda_bwd_recompute"


def _finite_outputs(outputs):
    """过滤 None 输出，并检查浮点输出是否有限。

    自定义 OPP 会盖掉 aclnnIsFinite（561103），NPU 输出先拷到 CPU 再检查。
    """
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    visible = []
    for output in outputs:
        if output is None or not isinstance(output, torch.Tensor):
            continue
        probe = output.detach()
        if probe.device.type != "cpu":
            probe = probe.cpu()
        if probe.is_floating_point() and not torch.isfinite(probe.float()).all().item():
            raise RuntimeError("输出包含 NaN 或 Inf")
        visible.append(output)
    return tuple(visible)


def _bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    if value is None:
        return default
    return bool(value)


def _expand_hk_to_hv(tensor: torch.Tensor, hv: int) -> torch.Tensor:
    hk = tensor.shape[1]
    group = max(int(hv) // int(hk), 1)
    if group == 1:
        return tensor
    return tensor.repeat_interleave(group, dim=1)


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    if dtype_name == "fp16":
        dtype_name = "bf16"
    g_dtype = str(spec.get("g_dtype", dtype_name)).lower()
    beta_dtype = str(spec.get("beta_dtype", dtype_name)).lower()
    calc_q = _calc_dtype(dtype_name, high_precision)
    calc_g = _calc_dtype(g_dtype, high_precision)
    calc_beta = _calc_dtype(beta_dtype, high_precision)
    calc_fp = torch.float64 if high_precision else torch.float32
    seed = int(spec.get("seed", 20260817))
    B, HK, HV, T, K, V = (int(spec[x]) for x in ("B", "HK", "HV", "T", "K", "V"))
    chunk_size = int(spec.get("chunk_size", 64))
    inputs = {
        "q": _randn((B, HK, T, K), dtype_name, calc_q, device, seed + 1, 1.0),
        "k": _randn((B, HK, T, K), dtype_name, calc_q, device, seed + 2, 1.0),
        "v": _randn((B, HV, T, V), dtype_name, calc_q, device, seed + 3, 1.0),
        "g": _kda_gate((B, HV, T, K), g_dtype, calc_g, device, seed + 4),
        "beta": _rand((B, HV, T), beta_dtype, calc_beta, device, seed + 5, 0.1, 0.9),
        "A": _randn((B, HV, T, chunk_size), dtype_name, calc_q, device, seed + 6, 1.0),
        "A_log": _randn((HV,), "fp32", calc_fp, device, seed + 7, 0.05),
        "chunk_size": chunk_size,
        "use_gate": _bool(spec.get("use_gate", True)),
        "use_exp2": _bool(spec.get("use_exp2", True)),
        "lower_bound": float(spec.get("lower_bound", -5.0)),
    }
    if _bool(spec.get("has_dt_bias", True)):
        inputs["dt_bias"] = _randn((HV, K), "fp32", calc_fp, device, seed + 8, 0.05)
    if "seq_lengths" in spec:
        lengths = [int(length) for length in spec["seq_lengths"]]
        if B != 1 or any(length < 0 for length in lengths) or sum(lengths) != T:
            raise ValueError("varlen cases require B=1 and nonnegative seq_lengths summing to T")
        cu = [0]
        indices = []
        for seq, length in enumerate(lengths):
            cu.append(cu[-1] + length)
            for chunk in range((length + chunk_size - 1) // chunk_size):
                indices.extend((seq, chunk))
        inputs["cu_seqlens"] = cu
        inputs["chunk_indices"] = indices
    return inputs


def _input_chunks(inputs):
    tokens = inputs["g"].shape[2]
    chunk_size = int(inputs["chunk_size"])
    cu = inputs.get("cu_seqlens", [0, tokens])
    for bos, eos in zip(cu, cu[1:]):
        for start in range(bos, eos, chunk_size):
            yield start, min(start + chunk_size, eos)


def _fused_ref(inputs: dict[str, Any]):
    q, k, v, g, beta, a = (inputs[name] for name in ("q", "k", "v", "g", "beta", "A"))
    a_log = inputs["A_log"]
    dt_bias = inputs.get("dt_bias")
    calc = torch.float64 if q.dtype == torch.float64 else torch.float32
    q = q.to(calc)
    k = k.to(calc)
    v = v.to(calc)
    g = g.to(calc)
    beta = beta.to(calc)
    a = a.to(calc)
    a_log = a_log.to(calc)
    if dt_bias is not None:
        dt_bias = dt_bias.to(calc)

    hv = g.shape[1]
    tokens = g.shape[2]
    use_gate = _bool(inputs["use_gate"])
    use_exp2 = _bool(inputs["use_exp2"])
    lower_bound = float(inputs["lower_bound"])

    x = g
    if dt_bias is not None:
        x = x + dt_bias.view(1, hv, 1, -1)
    if use_gate:
        eig = torch.exp(a_log.view(1, hv, 1, 1))
        g_corr = lower_bound * torch.sigmoid(eig * x)
    else:
        g_corr = g
    scale = _RCP_LN2 if use_exp2 else 1.0
    gk = torch.empty_like(g_corr)
    for start, end in _input_chunks(inputs):
        gk[:, :, start:end] = torch.cumsum(g_corr[:, :, start:end], dim=2) * scale

    e2 = torch.exp2(gk) if use_exp2 else torch.exp(gk)
    q_hv = _expand_hk_to_hv(q, hv)
    k_hv = _expand_hk_to_hv(k, hv)
    beta_k = beta.unsqueeze(-1)
    qg = q_hv * e2
    kbg = k_hv * beta_k * e2
    vb = v * beta_k
    orig = inputs["q"].dtype
    mm_dtype = orig if orig != torch.float64 else calc
    kg = torch.empty_like(k_hv)
    w = torch.empty((q.shape[0], hv, tokens, k.shape[-1]), dtype=calc, device=q.device)
    u = torch.empty((v.shape[0], hv, tokens, v.shape[-1]), dtype=calc, device=v.device)
    for start, end in _input_chunks(inputs):
        gk_last = gk[:, :, end - 1 : end, :]
        delta = gk_last - gk[:, :, start:end]
        scale_k = torch.exp2(delta) if use_exp2 else torch.exp(delta)
        kg[:, :, start:end] = k_hv[:, :, start:end] * scale_k
        length = end - start
        # 同精度路径按 NPU cube 把 A/kbg/vb 量化到输出 dtype 再乘，避免 fp32 GEMM 把小值域误差压得过低。
        a_tile = a[:, :, start:end, :length].to(mm_dtype)
        kbg_tile = kbg[:, :, start:end].to(mm_dtype)
        vb_tile = vb[:, :, start:end].to(mm_dtype)
        w[:, :, start:end] = torch.matmul(a_tile, kbg_tile).to(calc)
        u[:, :, start:end] = torch.matmul(a_tile, vb_tile).to(calc)

    if orig == torch.float64:
        return gk if use_gate else None, w, u, qg, kg
    return (
        gk.to(torch.float32) if use_gate else None,
        w.to(orig),
        u.to(orig),
        qg.to(orig),
        kg.to(orig),
    )


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    """运行 CPU 同精度或 fp64 高精度标杆。"""
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=high_precision)
    return _fused_ref(inputs)


