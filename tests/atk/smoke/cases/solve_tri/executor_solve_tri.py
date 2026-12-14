"""solve_tri smoke with a CPU control and an FP64 reference."""

from __future__ import annotations

import random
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
    _canonical_chunk_indices,
    _case_spec,
    _finite_tuple,
    _marker_device,
    _orig_dtype,
)

OP_NAME = "solve_tri"


def _packed_offsets(spec: dict[str, Any]) -> list[int]:
    lengths = spec.get("seqlens")
    total = int(spec["T"])
    if lengths:
        lengths = [int(n) for n in lengths]
        # A2 supports empty subsequences inside a non-empty packed input.
        min_length = 0 if spec.get("soc") == "ascend910b" else 1
        if total <= 0 or min(lengths) < min_length or sum(lengths) != total:
            raise ValueError(f"Invalid seqlens for T={total}: {lengths}")
    else:
        # Preserve the standalone generator's deterministic split without
        # mutating the ATK worker's global random state.
        chunk = int(spec["chunk_size"])
        count = min(int(spec.get("num_seqs", 1)), max(1, total // chunk))
        if count == 1:
            return [0, total]
        lengths = [chunk] * count
        rng = random.Random(int(spec["seed"]))
        for _ in range(total - count * chunk):
            lengths[rng.randrange(count)] += 1
    return list(accumulate(lengths, initial=0))


def _transpose(x: torch.Tensor, layout: str) -> torch.Tensor:
    """Switch between the user layout and [B,T,H,C] or [T,H,C]."""
    if layout in {"bnsd", "ntd"}:
        return x.transpose(-3, -2).contiguous()
    return x


def _sequences(x, offsets):
    if offsets is None:
        yield from x
    else:
        for start, end in zip(offsets, offsets[1:]):
            yield x[start:end]


def build_inputs(spec: dict[str, Any], device: torch.device) -> dict[str, Any]:
    layout = spec["layout"].lower()
    if layout not in {"bsnd", "bnsd", "tnd", "ntd"}:
        raise ValueError(f"Unsupported layout: {layout}")
    packed = layout in {"tnd", "ntd"}
    offsets = _packed_offsets(spec) if packed else None
    tokens, heads, chunk = (int(spec[key]) for key in ("T", "H", "chunk_size"))
    shape = (tokens, heads, chunk) if packed else (int(spec["B"]), tokens, heads, chunk)
    x = torch.zeros(shape, dtype=_orig_dtype(spec["dtype"]))
    seed = int(spec["seed"])
    generator = torch.Generator(device="cpu")
    for seq, data in enumerate(_sequences(x, offsets)):
        base = seed + seq * (100000 if packed else 10000)
        for head in range(heads):
            for index, start in enumerate(range(0, len(data), chunk)):
                rows = data[start:start + chunk, head]
                generator.manual_seed(base + head * 1000 + index)
                block = torch.randn(rows.shape, generator=generator, dtype=torch.float32) * 0.1
                rows.copy_(torch.tril(block, diagonal=-1))
    return {
        "x": _transpose(x, layout).to(device),
        "cu_seqlens": offsets,
        "chunk_indices": _canonical_chunk_indices(offsets, chunk),
        "layout": layout,
    }


def run_cpu(spec: dict[str, Any], high_precision: bool = False) -> torch.Tensor:
    """Invert each valid block of I + L using the same quantized input as DUT."""
    inputs = build_inputs(spec, torch.device("cpu"))
    layout, offsets = inputs["layout"], inputs["cu_seqlens"]
    dtype = torch.float64 if high_precision else torch.float32
    x = _transpose(inputs["x"], layout).to(dtype)
    result = torch.zeros_like(x)
    chunk = x.shape[-1]
    eye = torch.eye(chunk, dtype=dtype)
    for data, out in zip(_sequences(x, offsets), _sequences(result, offsets)):
        for start in range(0, len(data), chunk):
            n = min(chunk, len(data) - start)
            for head in range(data.shape[1]):
                block = data[start:start + n, head, :n]
                out[start:start + n, head, :n] = torch.linalg.inv(eye[:n, :n] + block)
    if not high_precision:
        result = result.to(inputs["x"].dtype)
    return _transpose(result, layout)


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    from fla_npu.ops import ascendc

    inputs = build_inputs(spec, _marker_device(input_data))
    layout = inputs["layout"]
    out = ascendc.solve_tri(
        inputs["x"],
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        layout=layout,
    )
    # Ignore only the unused columns of the last partial block per sequence.
    work = _transpose(out, layout)
    chunk = work.shape[-1]
    for seq in _sequences(work, inputs["cu_seqlens"]):
        tail = len(seq) % chunk
        if tail:
            seq[-tail:, :, tail:] = 0
    return _transpose(work, layout)


@register("executor_solve_tri")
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
