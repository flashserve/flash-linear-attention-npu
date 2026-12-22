from __future__ import annotations
import ascend_ops  # noqa: F401
import pytest
"""chunk_gated_delta_rule_bwd_dhu direct-launch test.

输入生成、CPU 标杆、run_cpu、run_npu 和 FunctionApi 都放在本算子目录中。

CPU 标杆直接复用 `torch_custom/fla_npu/test/test_bwd_dhu.py` 里的
`chunk_gated_delta_rule_bwd_dhu_cpu`（真标杆，非 zeros stub）；输入全部为非零随机业务输入。
"""


import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F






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

OP_NAME = "chunk_gated_delta_rule_bwd_dhu"

from cpu_reference import (
    chunk_gated_delta_rule_bwd_dhu_cpu as _bwd_dhu_reference,
    create_bwd_dhu_random_inputs, effective_scale, generate_cu_seqlens,
    prepare_chunk_indices, scale_for_compute_dtype,
)
import cpu_reference as _cpu_reference_module


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    calc_dtype = _calc_dtype(dtype_name, high_precision)
    seed = int(spec.get("seed", 20260817))
    B, HK, HV, T, K, V = (int(spec[x]) for x in ("B", "HK", "HV", "T", "K", "V"))
    chunk_size = int(spec["chunk_size"])
    state_v_first = bool(spec.get("state_v_first", False))
    state_tail = (V, K) if state_v_first else (K, V)
    cu_seqlens = spec.get("cu_seqlens")
    if cu_seqlens is not None and (B != 1 or cu_seqlens[-1] != T):
        raise ValueError("变长用例要求 B=1 且 cu_seqlens[-1]=T")
    state_count = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    gate_dtype = torch.float64 if high_precision else torch.float32
    use_gk = bool(spec.get("use_gk", False))
    return {
        "q": _randn((B, HK, T, K), dtype_name, calc_dtype, device, seed + 1),
        "k": _randn((B, HK, T, K), dtype_name, calc_dtype, device, seed + 2),
        "w": _randn((B, HV, T, K), dtype_name, calc_dtype, device, seed + 3),
        "do": _randn((B, HV, T, V), dtype_name, calc_dtype, device, seed + 4),
        "dv": _randn((B, HV, T, V), dtype_name, calc_dtype, device, seed + 5),
        "g": None if use_gk else _gate((B, HV, T), gate_dtype, device, seed + 6),
        "gK": _kda_gate((B, HV, T, K), dtype_name, calc_dtype, device, seed + 6) if use_gk else None,
        "h0": (
            _randn((state_count, HV, *state_tail), dtype_name, calc_dtype, device, seed + 7)
            if bool(spec.get("with_h0", False))
            else None
        ),
        "dht": (
            _randn((state_count, HV, *state_tail), dtype_name, calc_dtype, device, seed + 8)
            if bool(spec.get("with_dht", False)) else None
        ),
        "cu_seqlens": cu_seqlens,
        "chunk_indices": (
            _cpu_reference_module.prepare_chunk_indices(cu_seqlens, chunk_size)
            if cu_seqlens is not None else None
        ),
        "chunk_size": chunk_size,
        "scale": float(spec.get("scale", 1.0 / math.sqrt(K))),
    }


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    """运行 CPU 高精度 golden。"""
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=high_precision)
    return _bwd_dhu_reference(
        inputs["q"],
        inputs["k"],
        inputs["w"],
        inputs["do"],
        inputs["dv"],
        g=inputs["g"],
        gK=inputs["gK"],
        h0=inputs["h0"],
        dht=inputs["dht"],
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        scale=inputs["scale"],
        chunk_size=inputs["chunk_size"],
        # 公共 CPU 节点始终传入 high_precision=True，使用 fp64 完成标杆计算。
        golden_mode="fp64" if high_precision else "npu",
        state_v_first=bool(spec.get("state_v_first", False)),
        nt_first=True,
        use_exp2=bool(spec.get("use_gk", False)),
    )

# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

def _assert_cpu_reference(spec):
    expected = run_cpu(spec, high_precision=False)
    inputs = build_inputs(spec, torch.device("npu"), high_precision=False)
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_dhu(
        inputs["q"], inputs["k"], inputs["w"], inputs["do"], inputs["dv"],
        inputs["scale"], inputs["chunk_size"], g=inputs["g"], gK=inputs["gK"],
        h0=inputs["h0"], dht=inputs["dht"],
        cu_seqlens=inputs["cu_seqlens"], chunk_indices=inputs["chunk_indices"],
        use_exp2=bool(spec.get("use_gk", False)),
        transpose_state_layout=bool(spec.get("state_v_first", False)),
    )
    _check_outputs(actual, expected, inputs["q"].dtype)


def _check_outputs(actual, expected, dtype):
    assert len(actual) == len(expected) == 3
    for result, reference in zip(actual, expected):
        if reference is None:
            assert result is None
        else:
            assert result.dtype == dtype
            torch.testing.assert_close(result.cpu().float(), reference.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("v_dim,chunk_size", [(128, 64), (256, 128)])
@pytest.mark.parametrize("use_gk", [False, True])
@pytest.mark.parametrize("state_v_first", [False, True])
def test_chunk_gated_delta_rule_bwd_dhu(dtype, v_dim, chunk_size, use_gk, state_v_first):
    _assert_cpu_reference({
        "B": 1,
        "HK": 2,
        "HV": 4,
        "T": 131,
        "K": 128,
        "V": v_dim,
        "chunk_size": chunk_size,
        "dtype": dtype,
        "use_gk": use_gk,
        "with_h0": True,
        "with_dht": True,
        "state_v_first": state_v_first,
        "cu_seqlens": [0, 2, 131],
        "seed": 20260911 + v_dim + int(use_gk),
    })


def test_chunk_gated_delta_rule_bwd_dhu_rejects_unpaired_metadata():
    q = torch.randn((1, 2, 64, 128), device="npu", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="cu_seqlens and chunk_indices"):
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_dhu(
            q, q, q, q, q, 128 ** -0.5, 64,
            g=torch.randn((1, 2, 64), device="npu", dtype=torch.bfloat16),
            cu_seqlens=[0, 64], chunk_indices=None,
        )


def test_chunk_gated_delta_rule_bwd_dhu_interface_exist():
    assert hasattr(torch.ops.ascend_ops, "chunk_gated_delta_rule_bwd_dhu")


@pytest.mark.parametrize("hk,hv,tokens,dtype,gate_dtype", [
    (2, 4, 128, torch.float16, torch.float16),
    (2, 4, 128, torch.bfloat16, torch.bfloat16),
    (2, 4, 128, torch.bfloat16, torch.float32),
    (2, 4, 128, torch.float16, torch.float32),
    (4, 4, 128, torch.bfloat16, torch.bfloat16),
    (4, 8, 512, torch.bfloat16, torch.bfloat16),
    (4, 8, 512, torch.bfloat16, torch.float32),
    (2, 4, 256, torch.bfloat16, torch.bfloat16),
])
def test_dhu_without_state(hk, hv, tokens, dtype, gate_dtype):
    # Keep the original direct-launch inputs and use the same reference as ATK.
    ref = _cpu_reference_module
    torch.manual_seed(0)
    q, k, w, do, dv, g = ref.create_bwd_dhu_random_inputs(1, hk, hv, tokens, 128, 128, dtype, gate_dtype)
    varlen = tokens == 512
    scale = ref.scale_for_compute_dtype(ref.effective_scale(0.011 if varlen else 0.088, 128), dtype)
    cu = ref.generate_cu_seqlens(4, tokens) if varlen else None
    indices = ref.prepare_chunk_indices(cu, 64) if varlen else None
    expected = ref.chunk_gated_delta_rule_bwd_dhu_cpu(
        q, k, w, do, dv, g=g, scale=scale, chunk_size=64, cu_seqlens=cu,
        chunk_indices=indices, golden_mode="npu", nt_first=True,
    )
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_dhu(
        q.npu(), k.npu(), w.npu(), do.npu(), dv.npu(), scale, 64,
        g=g.npu(), cu_seqlens=cu, chunk_indices=indices,
    )
    _check_outputs(actual, expected, dtype)
