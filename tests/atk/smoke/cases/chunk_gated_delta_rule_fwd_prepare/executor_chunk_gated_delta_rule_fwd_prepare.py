"""chunk_gated_delta_rule_fwd_prepare smoke with a CPU control and an FP64 reference."""

from __future__ import annotations

import json
import os
import sys
from itertools import accumulate
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from _ascendc_common_executor import (
    _case_spec,
    _finite_tuple,
    _marker_device,
    _orig_dtype,
    _randn,
)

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


def build_inputs(spec: dict[str, Any], device: torch.device) -> dict[str, Any]:
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    if dtype_name != "bf16":
        raise ValueError(f"q/k/v dtype must be bf16, got {dtype_name!r} (fp16 unsupported)")
    calc_dtype = _orig_dtype(dtype_name)
    seed = int(spec.get("seed", 20260817))
    B, HK, HV, T, K, V = (int(spec[x]) for x in ("B", "HK", "HV", "T", "K", "V"))
    chunk_size = int(spec.get("chunk_size", 64))
    g_name = _gate_io_name(spec, "g_dtype")
    beta_name = _gate_io_name(spec, "beta_dtype")
    if g_name != beta_name:
        raise ValueError(f"g/beta dtype must match, got g={g_name} beta={beta_name}")
    g_calc = _orig_dtype(g_name)
    beta_calc = _orig_dtype(beta_name)
    seqlens = _parse_seqlens(spec, B, T)
    cu = None
    if seqlens is not None:
        cu = torch.tensor(list(accumulate(seqlens, initial=0)), device=device, dtype=torch.int64)
    # External L2 normalization is input preparation. Round it identically
    # before moving Q and K to either the DUT or a reference node.
    q = _randn((B, HK, T, K), dtype_name, calc_dtype, torch.device("cpu"), seed + 1)
    k = _randn((B, HK, T, K), dtype_name, calc_dtype, torch.device("cpu"), seed + 2)
    if not bool(spec.get("use_qk_l2norm_in_kernel", True)):
        q = torch.nn.functional.normalize(q.float(), p=2, dim=-1).to(q.dtype)
        k = torch.nn.functional.normalize(k.float(), p=2, dim=-1).to(k.dtype)
    use_gate = bool(spec.get("use_gate_in_kernel", False))
    distribution = "normal" if use_gate else "negative_half_normal"
    if spec.get("g_distribution", distribution) != distribution:
        raise ValueError(f"Expected g_distribution={distribution} for use_gate_in_kernel={use_gate}")
    g = _randn((B, HV, T), g_name, g_calc, torch.device("cpu"), seed + 4, 0.2)
    a_log = dt_bias = None
    if use_gate:
        alog_name = _gate_io_name(spec, "a_log_dtype")
        dt_name = _gate_io_name(spec, "dt_bias_dtype")
        if alog_name != g_name or dt_name != g_name:
            raise ValueError(
                f"a_log/dt_bias dtype must match g/beta, got "
                f"g={g_name} a_log={alog_name} dt_bias={dt_name}"
            )
        a_log = _randn((HV,), alog_name, g_calc, device, seed + 6, 0.1)
        dt_bias = _randn((HV,), dt_name, g_calc, device, seed + 7, 0.1)
    else:
        # External log-gate: preserve the sampled magnitudes and enforce only the sign.
        g = -g.abs()
    return {
        "q": q.to(device),
        "k": k.to(device),
        "v": _randn((B, HV, T, V), dtype_name, calc_dtype, device, seed + 3),
        "g": g.to(device),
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


# Match the exp2 scaling constant in the standalone GDN reference.
RCP_LN2 = 1.4426950216


def _normalize(x, dtype):
    values = x.to(dtype)
    rstd = torch.rsqrt(values.square().sum(dim=-1) + 1e-6)
    return (values * rstd.unsqueeze(-1)).to(x.dtype), rstd


def _chunk_cumsum(g, chunk, use_exp2):
    batch, length, heads = g.shape
    padded = torch.nn.functional.pad(g, (0, 0, 0, -length % chunk))
    blocks = padded.reshape(batch, -1, chunk, heads)
    if blocks.dtype == torch.float64:
        sums = blocks.cumsum(dim=2)
    else:
        # Explicitly round each addition to FP32 for the control.
        acc = torch.zeros_like(blocks[:, :, 0])
        prefix = []
        for step in blocks.unbind(2):
            acc = acc + step
            prefix.append(acc)
        sums = torch.stack(prefix, dim=2)
    if use_exp2:
        sums = sums * RCP_LN2
    return sums.flatten(1, 2)[:, :length]


def _sequence(k, v, g, beta, inputs):
    """Compute cumulative gates, (I + L)^-1, W and U for one sequence span."""
    chunk = inputs["chunk_size"]
    use_exp2 = inputs["use_exp2"]
    batch, length, key_heads, _ = k.shape
    heads = v.shape[2]
    if heads % key_heads:
        raise ValueError(f"Value heads {heads} must be a multiple of key heads {key_heads}")
    exp = torch.exp2 if use_exp2 else torch.exp
    if inputs["use_gate_in_kernel"]:
        bias = inputs["dt_bias"].to(g.dtype)
        g = -inputs["a_log"].to(g.dtype).exp() * torch.nn.functional.softplus(g + bias)
    g_sum = _chunk_cumsum(g, chunk, use_exp2)
    dtype = g_sum.dtype
    pad = -length % chunk

    def blocks(x):
        # [B,T,H,D] -> [B,H,num_chunks,chunk,D]
        x = torch.nn.functional.pad(x.to(dtype), (0, 0, 0, 0, 0, pad))
        return x.reshape(batch, -1, chunk, heads, x.shape[-1]).permute(0, 3, 1, 2, 4)

    def unpack(x):
        return x.permute(0, 2, 3, 1, 4).reshape(batch, length + pad, heads, -1)[:, :length]

    keys = blocks(k.repeat_interleave(heads // key_heads, dim=2))
    values = blocks(v)
    gates = blocks(g_sum.unsqueeze(-1))
    weights = blocks(beta.unsqueeze(-1))
    lower = torch.ones(chunk, chunk, dtype=torch.bool).tril(-1)
    delta = gates - gates.transpose(-1, -2)
    # Mask before exp to avoid overflow above the diagonal.
    decay = exp(delta.masked_fill(~lower, 0.0))
    matrix = (keys @ keys.transpose(-1, -2)) * decay * weights * lower
    inverse = torch.linalg.inv(torch.eye(chunk, dtype=dtype) + matrix).to(k.dtype)

    # Materialize BF16 A, Vb and Kbg in the control. The golden stays FP64.
    vb = (values * weights).to(v.dtype)
    kbg = (keys * weights * exp(gates)).to(k.dtype)
    a = inverse.to(dtype)
    w = a @ kbg.to(dtype)
    u = a @ vb.to(dtype)
    return g_sum, unpack(w).to(k.dtype), unpack(u).to(v.dtype), unpack(inverse)


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    inputs = build_inputs(spec, torch.device("cpu"))
    dtype = torch.float64 if high_precision else torch.float32

    # Promote only after input quantization and optional external normalization.
    def to_bsnd(name):
        x = inputs[name].transpose(1, 2).contiguous()
        return x.double() if high_precision else x

    q, k, v = (to_bsnd(name) for name in ("q", "k", "v"))
    g, beta = (to_bsnd(name).to(dtype) for name in ("g", "beta"))
    q_rstd = k_rstd = None
    if inputs["use_qk_l2norm_in_kernel"]:
        q, q_rstd = _normalize(q, dtype)
        k, k_rstd = _normalize(k, dtype)
    if inputs["use_beta_sigmoid_in_kernel"]:
        beta = (2.0 if inputs["allow_neg_eigval"] else 1.0) * torch.sigmoid(beta)

    offsets = inputs["cu_seqlens"]
    bounds = offsets.tolist() if offsets is not None else [0, k.shape[1]]
    # Each packed sequence starts a fresh chunk, including after a partial tail.
    pieces = [
        _sequence(k[:, start:end], v[:, start:end], g[:, start:end], beta[:, start:end], inputs)
        for start, end in zip(bounds, bounds[1:])
    ]
    if len(pieces) == 1:
        g_sum, w, u, a = pieces[0]
    else:
        g_sum, w, u, a = (torch.cat(parts, dim=1) for parts in zip(*pieces))
    outputs = (q, k, q_rstd, k_rstd, beta, g_sum, w, u, a if inputs["output_a"] else None)
    return tuple(x.transpose(1, 2).contiguous() if x is not None else None for x in outputs)


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    inputs = build_inputs(spec, _marker_device(input_data))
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
        super().__init__(task_result)
        self.task_result = task_result

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # ATK may omit non_param inputs from kwargs. Recover the frozen case_spec.
        spec = _case_spec(input_data, OP_NAME, self.task_result.case_config)
        if self.device == "cpu":
            return _finite_tuple(run_cpu(spec, high_precision=bool(self.task_result.is_benchmark_task)))
        if self.device in {"npu", "pyaclnn"}:
            return _finite_tuple(run_npu(spec, input_data))
        raise RuntimeError(f"Unsupported {OP_NAME} smoke device: {self.device}")
