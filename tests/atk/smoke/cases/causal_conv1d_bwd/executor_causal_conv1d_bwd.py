"""causal_conv1d_bwd 的 ATK executor。

输入生成、CPU 标杆、run_cpu、run_npu 和 FunctionApi 都放在本算子目录中。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from _ascendc_common_executor import (
    _calc_dtype,
    _case_spec,
    _finite_tuple,
    _marker_device,
    _orig_dtype,
    _randn,
)


OP_NAME = "causal_conv1d_bwd"


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    calc_dtype = _calc_dtype(dtype_name, high_precision)
    seed = int(spec.get("seed", 20260817))
    B, T, D, W = (int(spec[x]) for x in ("B", "T", "D", "W"))

    def sample(shape, seed_offset, periodic_offset):
        if spec.get("input_pattern") != "periodic37":
            return _randn(shape, dtype_name, calc_dtype, device, seed + seed_offset)
        values = torch.arange(math.prod(shape), dtype=torch.float32) + seed % 37 + periodic_offset
        return ((values.remainder(37) - 18) / 64).reshape(shape).to(device=device, dtype=calc_dtype)

    if spec.get("input_pattern") == "cancel_pair":
        # 长序列抵消输入：首行 +big、末行 -big，其余行为 big*2^-26（低于 fp32 累加 half-ULP，
        # 线性累加会被吞掉），16 行树形归约可保留这些小值。
        big = 2.0 ** 20 if dtype_name == "bf16" else 2.0 ** 15
        dy = torch.full((B, T, D), big * 2.0 ** -26, dtype=calc_dtype, device=device)
        dy[:, 0, :] = big
        dy[:, -1, :] = -big
        inputs = {
            "x": torch.ones((B, T, D), dtype=calc_dtype, device=device),
            "weight": torch.ones((W, D), dtype=calc_dtype, device=device),
            "dy": dy,
        }
    else:
        inputs = {
            "x": sample((B, T, D), 1, 9),
            "weight": sample((W, D), 2, 11),
            "dy": sample((B, T, D), 3, 17),
        }
    if spec.get("with_y", False) or spec.get("activation", 0):
        # Construct the same quantized preactivation for the DUT and both references.
        x, weight = inputs["x"].cpu().float(), inputs["weight"].cpu().float()
        y = F.conv1d(x.transpose(1, 2), weight.T.unsqueeze(1), padding=W - 1, groups=D)
        inputs["y"] = y[:, :, :T].transpose(1, 2).contiguous().to(_orig_dtype(dtype_name)).to(device, calc_dtype)
    return inputs


def _activation_bwd_grad(dy, y, activation: int):
    """把上游梯度 dy 转成预激活位置的有效梯度 g。"""
    if activation == 0:
        return dy
    if activation in (1, 2):  # SiLU / Swish（当前等价）
        if y is None:
            raise ValueError("activation 为 1/2 时必须提供 yOptional。")
        sig = torch.sigmoid(y)
        return dy * sig * (1.0 + y * (1.0 - sig))
    raise ValueError(f"activation 仅支持 0/1/2，当前为 {activation!r}")


def _causal_conv1d_bwd_ref(
    inputs: dict[str, Any],
    y_optional=None,
    initial_state=None,
    dht=None,
    activation: int = 0,
    input_layout: str = "BSND",
    compare_dh0: bool = False,
):
    if input_layout not in {"BSND", "BSH"}:
        raise NotImplementedError(
            f"CPU 标杆当前仅覆盖固定长度 BSND/BSH 场景，收到 layout={input_layout!r}"
        )

    x_in, w_in, dy_in = inputs["x"], inputs["weight"], inputs["dy"]
    calc = x_in.dtype

    B, T, D = x_in.shape
    W = w_in.shape[0]

    x = x_in.detach().clone().to(calc).requires_grad_(True)
    weight = w_in.detach().clone().to(calc).requires_grad_(True)
    dy = dy_in.detach().to(calc)

    # ---- 构造带历史状态的输入：h0 提供序列开头依赖的 W-1 个历史时刻 ----
    if initial_state is None:
        h0 = torch.zeros((B, W, D), dtype=calc, device=x_in.device)
    else:
        h0 = initial_state.detach().clone().to(calc)
    h0.requires_grad_(True)

    # 状态 layout [B, W, D]，最后 W-1 个 slot 为紧邻序列起点的历史，slot 顺序与时间递增一致
    hist = h0[:, W - 1 :, :] if W == 1 else h0[:, -(W - 1) :, :]
    x_pad = x if W == 1 else torch.cat([hist, x], dim=1)

    # ---- 前向预激活输出（显式左填充，故 conv1d 不再补 padding）----
    y = F.conv1d(
        x_pad.permute(0, 2, 1).contiguous(),
        weight.t().unsqueeze(1).contiguous(),
        bias=None,
        padding=0,
        groups=D,
    ).permute(0, 2, 1).contiguous()[:, :T, :]

    # ---- 有效梯度 g，并把 dht 反传到序列尾部 ----
    g = _activation_bwd_grad(dy, y_optional.detach().to(calc) if y_optional is not None else None, activation)

    y.backward(g, retain_graph=dht is not None)

    dx = x.grad
    dw = weight.grad
    db = g.sum(dim=(0, 1))
    dh0 = h0.grad if h0.grad is not None else torch.zeros_like(h0)
    if initial_state is None:
        dh0 = torch.zeros((B, W, D), dtype=calc, device=x_in.device)

    if dht is not None:
        # State slot zero is reserved. The last W-1 rows of dx consume
        # slots 1..W-1, independently for each sequence.
        dht_c = dht.detach().to(calc)
        tail = min(W - 1, T)
        dx = dx.clone()
        dx[:, T - tail :, :] += dht_c[:, 1 : 1 + tail, :]

    outputs = (
        dx.to(x_in.dtype),
        dw.to(w_in.dtype),
        db.to(dy_in.dtype),
    )
    return (*outputs, dh0.to(x_in.dtype)) if compare_dh0 else outputs


def _state_inputs(spec, device, high_precision=False):
    """Construct identical rounded values before casting for the high precision path."""
    b, t, d, w = (int(spec[k]) for k in ("B", "T", "D", "W"))
    layout = spec["input_layout"]
    loc = spec.get("query_start_loc")
    if layout in ("TND", "NTD"):
        if not loc or len(loc) != b + 1 or loc[0] != 0 or loc[-1] != t:
            raise ValueError("Expected B+1 segment offsets from 0 to T")
        if any(r - l < w for l, r in zip(loc, loc[1:])):
            raise ValueError("This reference requires each sequence to have at least W tokens")
    elif loc is not None or t < w or layout not in ("BSND", "BSH", "BNSD"):
        raise ValueError("Invalid dense dimensions")
    if spec.get("activation", 0) or spec.get("with_y"):
        raise ValueError("The state-gradient suite tests the linear activation")
    dtype = spec["dtype"]
    calc = _calc_dtype(dtype, high_precision)

    def sample(shape, offset):
        return _randn(shape, dtype, calc, device, int(spec["seed"]) + offset)

    shape = (t, d) if loc else (b, t, d)
    return dict(x=sample(shape, 1), weight=sample((w, d), 2), dy=sample(shape, 3),
                initial_state=sample((b, w, d), 4) if spec["initial_state"] else None,
                dht=sample((b, w, d), 5) if spec["dht"] else None)


def _state_reference(spec, device, high_precision):
    data = _state_inputs(spec, device, high_precision)
    loc = spec.get("query_start_loc")
    if not loc:
        return _causal_conv1d_bwd_ref(data, initial_state=data["initial_state"],
                                     dht=data["dht"], compare_dh0=True)
    parts = []
    for i, (start, end) in enumerate(zip(loc, loc[1:])):
        seq = dict(x=data["x"][None, start:end], weight=data["weight"],
                   dy=data["dy"][None, start:end])
        state = data["initial_state"][i:i+1] if spec["initial_state"] else None
        tail = data["dht"][i:i+1] if spec["dht"] else None
        parts.append(_causal_conv1d_bwd_ref(seq, initial_state=state, dht=tail,
                                           compare_dh0=True))
    dx, dw, db, dh0 = zip(*parts)
    return (torch.cat(dx, dim=1).squeeze(0), torch.stack(dw).sum(0),
            torch.stack(db).sum(0), torch.cat(dh0, dim=0))


def _state_dut(spec, device):
    from fla_npu.ops import ascendc

    data = _state_inputs(spec, device)
    dy, layout = data["dy"], spec["input_layout"]
    if layout in ("BNSD", "NTD"):
        dy = dy.unflatten(-1, (2, -1)).transpose(-3, -2).contiguous()
    outputs = ascendc.npu_causal_conv1d_bwd(
        data["x"], None, data["weight"], dy, data["initial_state"], data["dht"],
        query_start_loc=spec.get("query_start_loc"), activation=0, input_layout=layout,
    )
    if len(outputs) != 4 or outputs[3] is None:
        raise RuntimeError("Expected dx, dw, db and dh0")
    return outputs



def run_torch_ref(
    spec: dict[str, Any],
    device: torch.device,
    high_precision: bool = False,
):
    """使用 PyTorch 小算子拼接作为参考实现，可运行在 CPU 或 CUDA GPU。"""
    if spec.get("compare_dh0"):
        return _state_reference(spec, device, high_precision)
    inputs = build_inputs(spec, device, high_precision=high_precision)
    return _causal_conv1d_bwd_ref(
        inputs,
        y_optional=inputs.get("y"),
        activation=spec.get("activation", 0),
        input_layout=spec.get("input_layout", "BSND"),
    )


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    """运行 CPU PyTorch reference。"""
    return run_torch_ref(
        spec,
        torch.device("cpu"),
        high_precision=high_precision,
    )


def run_gpu(spec: dict[str, Any], high_precision: bool = False, device_id=0):
    """运行 GPU PyTorch reference。"""
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到可用 CUDA GPU，无法运行 gpu reference。")
    device = torch.device(f"cuda:{device_id}")

    return run_torch_ref(
        spec,
        device,
        high_precision=high_precision,
    )



def run_npu(spec: dict[str, Any], input_data: InputDataset):
    """运行 NPU DUT。"""
    if spec.get("compare_dh0"):
        return _state_dut(spec, _marker_device(input_data))
    inputs = build_inputs(spec, _marker_device(input_data), high_precision=False)
    from fla_npu.ops import ascendc

    return ascendc.npu_causal_conv1d_bwd(
        inputs["x"], inputs.get("y"), inputs["weight"], inputs["dy"],
        activation=spec.get("activation", 0), input_layout=spec.get("input_layout", "BSND"),
    )[:3]


@register("executor_causal_conv1d_bwd")
class FunctionApi(BaseApi):
    """ATK 执行入口。"""

    def __init__(self, task_result: TaskResult):
        super(FunctionApi, self).__init__(task_result)
        self.is_benchmark_task = bool(task_result.is_benchmark_task)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        spec = _case_spec(input_data, OP_NAME, self.task_result.case_config)
        if self.device in {"npu", "pyaclnn"}:
            outputs = run_npu(spec, input_data)
        elif self.device == "cpu":
            outputs = run_cpu(spec, self.is_benchmark_task)
        elif self.device == "gpu":
            outputs = run_gpu(spec, self.is_benchmark_task)
        else:
            raise RuntimeError(
                f"{OP_NAME} 仅支持 NPU、CPU 与 GPU设备，"
                f"当前设备：{self.device!r}"
            )

        return _finite_tuple(outputs)
