"""SolveTri smoke: NPU DUT, CPU FP32 inverse control, CPU FP64 inverse golden.

The upstream GPU Triton control is replaced explicitly; input construction,
seeds and valid-tail masking are preserved. See README.md for provenance.
"""

from __future__ import annotations

import json
import random
from typing import Any, List

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp64": torch.float64,
}


def _to_python(value):
    """把 ATK 传入的 Tensor/bytes 标量转成普通 Python 对象。"""
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _as_bool(value) -> bool:
    value = _to_python(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _as_seqlens(value) -> List[int] | None:
    value = _to_python(value)
    if value in (None, "", []):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        value = json.loads(text) if text.startswith("[") else [part for part in text.split(",") if part.strip()]
    return [int(item) for item in value]


def _normalize_spec(spec: dict[str, Any], op_name: str) -> dict[str, Any]:
    """把 ATK 散字段 / case_spec JSON 收成同一套生成合同。"""
    spec = dict(spec)
    spec.setdefault("op", op_name)
    spec.setdefault("dtype", "bf16")
    for key in ("B", "H", "T", "chunk_size", "num_seqs", "seed", "case_id"):
        if spec.get(key) is not None:
            spec[key] = int(spec[key])
    if spec.get("aligned") is not None:
        spec["aligned"] = _as_bool(spec["aligned"])
    seqlens = _as_seqlens(spec.get("seqlens"))
    if seqlens:
        spec["seqlens"] = seqlens
        spec["num_seqs"] = len(seqlens)
        spec["T"] = sum(seqlens)
    elif "seqlens" in spec:
        spec.pop("seqlens", None)
    spec["layout"] = str(spec.get("layout", "bsnd")).lower()
    spec["dtype"] = str(spec.get("dtype", "bf16")).lower()
    return spec


def _case_spec(input_data, op_name: str, case_config=None):
    """读取 case_spec；ATK 常丢掉 non_param，这时用散字段拼回。"""
    raw = _to_python(input_data.kwargs.get("case_spec"))
    if not raw and case_config is not None:
        raw = case_config.get_input_data_config(name="case_spec").range_values
    spec: dict[str, Any] = {}
    if raw:
        if isinstance(raw, str):
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                spec.update(loaded)
        elif isinstance(raw, dict):
            spec.update(raw)
        else:
            raise TypeError(f"case_spec 类型不支持：{type(raw)!r}")
    for key, value in input_data.kwargs.items():
        if key == "case_spec" or isinstance(value, torch.Tensor):
            continue
        parsed = _to_python(value)
        if parsed is None:
            continue
        spec.setdefault(key, parsed)
    return _normalize_spec(spec, op_name)


def _marker_device(input_data):
    """取 ATK marker tensor 所在设备，用于在 NPU 节点上构造真实输入。"""
    for value in input_data.kwargs.values():
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cpu")


def _orig_dtype(name: str):
    """把 case_spec 中的 dtype 名称转成 torch dtype。"""
    return _DTYPE_MAP.get(str(name).lower(), torch.bfloat16)


def _calc_dtype(name: str, high_precision: bool):
    """golden 先按 fp32 生成再升到 fp64；其余路径用用例原始精度。"""
    if high_precision:
        return torch.float32
    return _orig_dtype(name)


def _finite_tuple(outputs):
    """过滤 None 输出并检查有限值，保留计算精度。"""
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    visible = []
    for output in outputs:
        if output is None or not isinstance(output, torch.Tensor):
            continue
        check = output.detach()
        if check.is_floating_point() and not torch.isfinite(check.float()).all().item():
            raise RuntimeError("输出包含 NaN 或 Inf")
        visible.append(output)
    return tuple(visible)

OP_NAME = "solve_tri"


def _make_lower_tri_block(actual_size: int, chunk_size: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """生成严格下三角块（对角线为0）。"""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    block = torch.randn(actual_size, chunk_size, generator=gen, dtype=torch.float32) * 0.1
    block[:, :actual_size] = torch.tril(block[:, :actual_size], diagonal=-1)
    if chunk_size > actual_size:
        block[:, actual_size:] = 0
    return block.to(dtype)


def _generate_cu_seqlens(num_seqs: int, total_T: int, chunk_size: int, seed: int) -> List[int]:
    """生成 TND 模式的 cu_seqlens。每个序列至少 chunk_size；total_T 不够时减少 num_seqs。"""
    random.seed(seed)
    if num_seqs == 1:
        return [0, total_T]

    min_len = chunk_size
    max_seqs = total_T // min_len
    if max_seqs < num_seqs:
        num_seqs = max(1, max_seqs)

    if num_seqs == 1:
        return [0, total_T]

    remaining = total_T - num_seqs * min_len
    seq_lens = [min_len] * num_seqs
    for _ in range(remaining):
        idx = random.randint(0, num_seqs - 1)
        seq_lens[idx] += 1

    cu_seqlens = [0]
    for length in seq_lens:
        cu_seqlens.append(cu_seqlens[-1] + length)
    return cu_seqlens


def _prepare_chunk_indices(cu_seqlens: List[int], chunk_size: int) -> List[int]:
    """生成 TND 模式的 chunk_indices (flatten)。"""
    indices = []
    num_seqs = len(cu_seqlens) - 1
    for seq_idx in range(num_seqs):
        bos = cu_seqlens[seq_idx]
        eos = cu_seqlens[seq_idx + 1]
        seq_len = eos - bos
        num_chunks = (seq_len + chunk_size - 1) // chunk_size
        for chunk_idx in range(num_chunks):
            indices.extend([seq_idx, chunk_idx])
    return indices


def build_inputs_bsnd(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    """构造 BSND 格式输入。"""
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    orig_dtype = _orig_dtype(dtype_name)
    calc_dtype = _calc_dtype(dtype_name, high_precision)
    seed = int(spec.get("seed", 20260817))
    B, H, T, chunk_size = (int(spec[x]) for x in ("B", "H", "T", "chunk_size"))

    x = torch.zeros(B, T, H, chunk_size, dtype=calc_dtype, device="cpu")
    num_chunks = (T + chunk_size - 1) // chunk_size

    for b in range(B):
        for h in range(H):
            for c in range(num_chunks):
                s = c * chunk_size
                e = min(s + chunk_size, T)
                actual_size = e - s
                block_seed = seed + b * 10000 + h * 1000 + c
                block = _make_lower_tri_block(actual_size, chunk_size, calc_dtype, block_seed)
                x[b, s:e, h, :] = block

    x = x.to(orig_dtype).to(calc_dtype).to(device)
    return {"x": x, "cu_seqlens": None, "chunk_indices": None, "layout": "bsnd"}


def _cu_seqlens_from_spec(spec: dict[str, Any], seed: int) -> List[int]:
    """优先使用显式 seqlens，保证定长/变长与对齐可复现。"""
    raw = spec.get("seqlens")
    if raw:
        seqlens = [int(value) for value in raw]
        if not seqlens or any(length <= 0 for length in seqlens):
            raise ValueError(f"非法 seqlens：{seqlens}")
        cu_seqlens = [0]
        for length in seqlens:
            cu_seqlens.append(cu_seqlens[-1] + length)
        return cu_seqlens
    return _generate_cu_seqlens(
        int(spec.get("num_seqs", 1)),
        int(spec["T"]),
        int(spec["chunk_size"]),
        seed,
    )


def build_inputs_tnd(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    """构造 TND 格式输入。"""
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    orig_dtype = _orig_dtype(dtype_name)
    calc_dtype = _calc_dtype(dtype_name, high_precision)
    seed = int(spec.get("seed", 20260817))
    H, chunk_size = (int(spec[x]) for x in ("H", "chunk_size"))
    cu_seqlens = _cu_seqlens_from_spec(spec, seed)
    num_seqs = len(cu_seqlens) - 1
    chunk_indices = _prepare_chunk_indices(cu_seqlens, chunk_size)
    total_T = cu_seqlens[-1]

    x = torch.zeros(total_T, H, chunk_size, dtype=calc_dtype, device="cpu")

    for seq_idx in range(num_seqs):
        bos = cu_seqlens[seq_idx]
        eos = cu_seqlens[seq_idx + 1]
        seq_len = eos - bos
        num_chunks = (seq_len + chunk_size - 1) // chunk_size

        for h in range(H):
            for c in range(num_chunks):
                s = bos + c * chunk_size
                e = min(s + chunk_size, eos)
                actual_size = e - s
                block_seed = seed + seq_idx * 100000 + h * 1000 + c
                block = _make_lower_tri_block(actual_size, chunk_size, calc_dtype, block_seed)
                x[s:e, h, :] = block

    x = x.to(orig_dtype).to(calc_dtype).to(device)
    return {"x": x, "cu_seqlens": cu_seqlens, "chunk_indices": chunk_indices, "layout": "tnd"}


def _to_canonical_x(x: torch.Tensor, layout: str):
    """bnsd/ntd 转到 bsnd/tnd，便于复用 chunk 逆与尾块 mask。"""
    layout = str(layout).lower()
    if layout == "bnsd":
        return x.permute(0, 2, 1, 3).contiguous(), "bsnd"
    if layout == "ntd":
        return x.permute(1, 0, 2).contiguous(), "tnd"
    return x, layout


def _from_canonical_x(x: torch.Tensor, layout: str) -> torch.Tensor:
    layout = str(layout).lower()
    if layout == "bnsd":
        return x.permute(0, 2, 1, 3).contiguous()
    if layout == "ntd":
        return x.permute(1, 0, 2).contiguous()
    return x


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    """根据 layout 构造输入：bsnd/bnsd 定长，tnd/ntd 打包（可变长）。"""
    layout = str(spec.get("layout", "bsnd")).lower()
    if layout in {"tnd", "ntd"}:
        inputs = build_inputs_tnd(spec, device, high_precision)
        if layout == "ntd":
            inputs["x"] = inputs["x"].permute(1, 0, 2).contiguous()
            inputs["layout"] = "ntd"
        return inputs
    if layout not in {"bsnd", "bnsd"}:
        raise ValueError(f"不支持的 layout：{layout}")
    inputs = build_inputs_bsnd(spec, device, high_precision)
    if layout == "bnsd":
        inputs["x"] = inputs["x"].permute(0, 2, 1, 3).contiguous()
        inputs["layout"] = "bnsd"
    return inputs


def _inv_chunk(block: torch.Tensor) -> torch.Tensor:
    n = block.shape[0]
    eye = torch.eye(n, dtype=block.dtype, device=block.device)
    return torch.linalg.inv(eye + block)


def _mask_canonical(out: torch.Tensor, inputs: dict, chunk_size: int) -> torch.Tensor:
    layout = inputs["layout"]
    cu_seqlens = inputs.get("cu_seqlens")
    if layout == "bsnd":
        _, tokens, _, _ = out.shape
        num_chunks = (tokens + chunk_size - 1) // chunk_size
        last_actual = tokens - (num_chunks - 1) * chunk_size
        if last_actual < chunk_size:
            start = (num_chunks - 1) * chunk_size
            out[:, start:, :, last_actual:] = 0
        return out
    if layout == "tnd" and cu_seqlens is not None:
        for seq_idx in range(len(cu_seqlens) - 1):
            bos = cu_seqlens[seq_idx]
            eos = cu_seqlens[seq_idx + 1]
            num_chunks = (eos - bos + chunk_size - 1) // chunk_size
            last_chunk_start = bos + (num_chunks - 1) * chunk_size
            last_actual = eos - last_chunk_start
            if last_actual < chunk_size:
                out[last_chunk_start:eos, :, last_actual:] = 0
    return out


def _mask_output(out: torch.Tensor, inputs: dict, chunk_size: int) -> torch.Tensor:
    """尾块 padding 列清零，避免 ATK 全 tensor 比较吃到 kernel 残余。"""
    layout = inputs["layout"]
    work, canon = _to_canonical_x(out, layout)
    canon_inputs = dict(inputs)
    canon_inputs["layout"] = canon
    return _from_canonical_x(_mask_canonical(work, canon_inputs, chunk_size), layout)


def run_cpu(spec: dict[str, Any], high_precision: bool = True) -> torch.Tensor:
    """Same quantized inputs, FP32 control or FP64 inverse golden."""
    inputs = build_inputs(spec, torch.device("cpu"), high_precision=True)
    layout = inputs["layout"]
    compute_dtype = torch.float64 if high_precision else torch.float32
    x, canon = _to_canonical_x(inputs["x"].detach().cpu().to(compute_dtype), layout)
    chunk_size = int(spec["chunk_size"])
    result = torch.zeros_like(x)

    if canon == "tnd":
        cu_seqlens = inputs["cu_seqlens"]
        _, heads, _ = x.shape
        for seq_idx in range(len(cu_seqlens) - 1):
            bos, eos = cu_seqlens[seq_idx], cu_seqlens[seq_idx + 1]
            num_chunks = (eos - bos + chunk_size - 1) // chunk_size
            for head in range(heads):
                for chunk in range(num_chunks):
                    start = bos + chunk * chunk_size
                    end = min(start + chunk_size, eos)
                    actual = end - start
                    result[start:end, head, :actual] = _inv_chunk(x[start:end, head, :actual])
    else:
        batch, tokens, heads, _ = x.shape
        num_chunks = (tokens + chunk_size - 1) // chunk_size
        for batch_idx in range(batch):
            for head in range(heads):
                for chunk in range(num_chunks):
                    start = chunk * chunk_size
                    end = min(start + chunk_size, tokens)
                    actual = end - start
                    result[batch_idx, start:end, head, :actual] = _inv_chunk(
                        x[batch_idx, start:end, head, :actual]
                    )

    out = _from_canonical_x(result if high_precision else result.to(_orig_dtype(spec["dtype"])), layout)
    return _mask_output(out, inputs, chunk_size)


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    """运行 NPU DUT。"""
    inputs = build_inputs(spec, _marker_device(input_data), high_precision=False)
    from fla_npu.ops import ascendc

    out = ascendc.solve_tri(
        inputs["x"],
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        layout=inputs["layout"]
    )
    return _mask_output(out, inputs, int(spec["chunk_size"]))


@register("executor_solve_tri")
class FunctionApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)
        self.task_result = task_result

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        spec = _case_spec(input_data, OP_NAME, self.task_result.case_config)
        if self.device == "npu":
            output = run_npu(spec, input_data)
        elif self.device == "cpu":
            output = run_cpu(spec, high_precision=bool(self.task_result.is_benchmark_task))
        else:
            raise RuntimeError(f"Unsupported smoke device: {self.device}")
        return _finite_tuple(output)
