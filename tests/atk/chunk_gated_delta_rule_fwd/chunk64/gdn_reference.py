#!/usr/bin/env python3
"""GDN 大融合 core 的纯 CPU FP64 golden 实现。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import torch


@dataclass(frozen=True)
class GdnCase:
    batch: int
    k_heads: int
    v_heads: int
    tokens: int
    key_dim: int
    value_dim: int
    chunk_size: int
    scale: float
    scenario: str
    cu_seqlens: Optional[tuple[int, ...]] = None
    allow_neg_eigval: bool = False
    layout: str = "BNSD"
    state_v_first: bool = False
    use_qk_l2norm: bool = True
    use_beta_sigmoid: bool = True

    @property
    def output_final_state(self) -> bool:
        return self.scenario in {"state_initial_final", "state_zero_final"}

    @property
    def uses_initial_state(self) -> bool:
        return self.scenario.startswith("state_")

    @property
    def sequence_count(self) -> int:
        return len(self.cu_seqlens) - 1 if self.cu_seqlens is not None else self.batch

    def validate(self) -> None:
        if self.key_dim != 128:
            raise ValueError(f"GDN Phase6 要求 K=128，实际为 {self.key_dim}")
        if self.value_dim != 128:
            raise ValueError(f"固定 chunk64 融合路径要求 V=128，实际为 {self.value_dim}")
        if self.chunk_size != 64:
            raise ValueError(f"固定融合路径要求 chunk_size=64，实际为 {self.chunk_size}")
        if self.k_heads <= 0 or self.v_heads <= 0 or self.v_heads % self.k_heads != 0:
            raise ValueError(
                f"GVA 约束要求 Hk 能整除 Hv：Hk={self.k_heads}, Hv={self.v_heads}"
            )
        if self.scenario not in {
            "dense",
            "varlen",
            "state_initial_final",
            "state_initial_only",
            "state_zero_final",
        }:
            raise ValueError(f"未知场景：{self.scenario}")
        if self.cu_seqlens is None:
            return
        if self.batch != 1:
            raise ValueError("变长 BNSD 输入要求物理 batch=1")
        if (
            len(self.cu_seqlens) < 2
            or self.cu_seqlens[0] != 0
            or self.cu_seqlens[-1] != self.tokens
        ):
            raise ValueError(
                f"cu_seqlens 必须从 0 开始并以 T={self.tokens} 结束：{self.cu_seqlens}"
            )
        if any(left >= right for left, right in zip(self.cu_seqlens, self.cu_seqlens[1:])):
            raise ValueError(f"cu_seqlens 必须严格递增：{self.cu_seqlens}")


def canonical_chunk_indices(
    cu_seqlens: Optional[Iterable[int]], chunk_size: int
) -> Optional[list[int]]:
    if cu_seqlens is None:
        return None
    values = [int(value) for value in cu_seqlens]
    result: list[int] = []
    for sequence, (begin, end) in enumerate(zip(values, values[1:])):
        for local_chunk in range(math.ceil((end - begin) / chunk_size)):
            result.extend((sequence, local_chunk))
    return result


def sequence_ranges(case: GdnCase):
    if case.cu_seqlens is None:
        for batch_index in range(case.batch):
            yield batch_index, batch_index, 0, case.tokens
        return
    for sequence, (begin, end) in enumerate(zip(case.cu_seqlens, case.cu_seqlens[1:])):
        yield 0, sequence, int(begin), int(end)


def chunk_ranges(case: GdnCase):
    for batch_index, sequence, begin, end in sequence_ranges(case):
        for chunk_begin in range(begin, end, case.chunk_size):
            chunk_end = min(chunk_begin + case.chunk_size, end)
            yield batch_index, sequence, chunk_begin, chunk_end


def deterministic_initial_state(case: GdnCase) -> Optional[torch.Tensor]:
    if not case.uses_initial_state:
        return None
    shape = (case.sequence_count, case.v_heads, case.key_dim, case.value_dim)
    if case.scenario == "state_zero_final":
        return torch.zeros(shape, dtype=torch.float32)
    values = torch.arange(math.prod(shape), dtype=torch.float32)
    return (((values.remainder(257) - 128) * 1.0e-4).reshape(shape)).contiguous()


def effective_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    public_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """在 CPU 上冻结三条路径完全一致的实际算子输入，不修改输入数值。"""

    q = q.detach().cpu().to(public_dtype).contiguous()
    k = k.detach().cpu().to(public_dtype).contiguous()
    v = v.detach().cpu().to(public_dtype).contiguous()
    raw_g = raw_g.detach().cpu().float().contiguous()
    raw_beta = raw_beta.detach().cpu().float().contiguous()
    g = raw_g.to(torch.float32).contiguous()
    beta = raw_beta.to(public_dtype).contiguous()
    return q, k, v, g, beta


def _normalize_rows(x: torch.Tensor, high_precision: bool) -> torch.Tensor:
    """Keep the independent reference in FP64 and model the vector reduction in FP32."""
    values = x.double() if high_precision else x.float()
    squares = values.square()
    if high_precision:
        norm2 = squares.sum(-1, keepdim=True)
    else:
        # NormalizeRowsNzVF adds the even/odd lanes first, then reduces 64 lanes.
        while squares.shape[-1] > 1:
            squares = squares[..., 0::2] + squares[..., 1::2]
        norm2 = squares
    scale = 1.0 / torch.sqrt(norm2 + 1e-6)
    normalized = values * scale
    return normalized if high_precision else normalized.to(x.dtype)


def _fused_operands(q, k, beta, case: GdnCase, high_precision: bool):
    """Keep golden intermediates in FP64. Only the benchmark models BF16 rounding."""
    if case.use_qk_l2norm:
        q = _normalize_rows(q, high_precision)
        k = _normalize_rows(k, high_precision)
    if not case.use_beta_sigmoid:
        return q, k, beta.double() if high_precision else beta.float()
    beta = torch.sigmoid(beta.double()) if high_precision else 1.0 / (1.0 + torch.exp(-beta.float()))
    if case.allow_neg_eigval:
        beta = beta * 2.0
    return q, k, beta


def validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    case: GdnCase,
) -> None:
    case.validate()
    if tuple(q.shape) != (case.batch, case.k_heads, case.tokens, case.key_dim):
        raise ValueError(f"q shape 不匹配：{tuple(q.shape)}")
    if tuple(k.shape) != tuple(q.shape):
        raise ValueError(f"k shape 不匹配：{tuple(k.shape)}")
    if tuple(v.shape) != (case.batch, case.v_heads, case.tokens, case.value_dim):
        raise ValueError(f"v shape 不匹配：{tuple(v.shape)}")
    expected_gate = (case.batch, case.tokens, case.v_heads)
    if tuple(g.shape) != expected_gate or tuple(beta.shape) != expected_gate:
        raise ValueError(
            f"g/beta 应为 {expected_gate}，实际为 {tuple(g.shape)}/{tuple(beta.shape)}"
        )


def mask_a_contract(a: torch.Tensor, case: GdnCase) -> torch.Tensor:
    """只保留每个真实 chunk 的有效方阵，清零无定义 tail padding。"""

    masked = torch.zeros_like(a)
    for batch_index, _sequence, begin, end in chunk_ranges(case):
        valid = end - begin
        masked[batch_index, :, begin:end, :valid] = a[
            batch_index, :, begin:end, :valid
        ]
    return masked


def _low_precision_cast(operand: torch.Tensor) -> torch.Tensor:
    """kernel 的 bf16 操作数舍入（保留 FP32 计算 dtype）。"""

    return operand.to(torch.bfloat16).float()


def _low_precision_matmul(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """按 NPU 计算过程对齐：bf16 操作数 + FP32 累加。"""

    return _low_precision_cast(lhs) @ _low_precision_cast(rhs)




def _tree_cumsum(values: torch.Tensor) -> torch.Tensor:
    """与 NPU 的 shift-gather 前缀扫描对齐：log2 级树形累加，而非顺序 cumsum。"""

    result = values.clone()
    step = 1
    while step < result.numel():
        shifted = torch.zeros_like(result)
        shifted[step:] = result[:-step]
        result = result + shifted
        step *= 2
    return result


def _compute_cumsum_and_a(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    case: GdnCase,
    compute_dtype: torch.dtype = torch.float64,
    low_precision: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_compute = k.to(compute_dtype)
    g_compute = g.to(compute_dtype)
    beta_compute = beta.to(compute_dtype)
    g_cumsum = torch.zeros(
        (case.batch, case.tokens, case.v_heads), dtype=compute_dtype
    )
    a = torch.zeros(
        (case.batch, case.v_heads, case.tokens, case.chunk_size),
        dtype=compute_dtype,
    )
    head_ratio = case.v_heads // case.k_heads

    for batch_index, _sequence, begin, end in chunk_ranges(case):
        valid = end - begin
        eye = torch.eye(valid, dtype=compute_dtype)
        lower = torch.tril(torch.ones((valid, valid), dtype=torch.bool), diagonal=-1)
        for value_head in range(case.v_heads):
            key_head = value_head // head_ratio
            gate_slice = g_compute[batch_index, begin:end, value_head]
            if low_precision:
                # Fixed fused path uses the tree scan in the natural-exp domain.
                gate = _tree_cumsum(gate_slice)
            else:
                gate = torch.cumsum(gate_slice, dim=0)
            g_cumsum[batch_index, begin:end, value_head] = gate
            key = k_compute[batch_index, key_head, begin:end]
            score = (
                _low_precision_matmul(key, key.transpose(0, 1))
                if low_precision
                else key @ key.transpose(0, 1)
            )
            gate_scale = torch.exp(gate[:, None] - gate[None, :])
            raw = score * gate_scale * beta_compute[
                batch_index, begin:end, value_head
            ][:, None]
            raw = torch.where(lower, raw, torch.zeros_like(raw))
            inverse = torch.linalg.inv(eye + raw)
            a[batch_index, value_head, begin:end, :valid] = inverse

    return g_cumsum, a


def _chunk_gate_cumsum(gate_slice: torch.Tensor) -> torch.Tensor:
    """与固定 fused kernel 的自然域 shift-gather 树形扫描对齐。"""
    return _tree_cumsum(gate_slice)


def _compute_chunked_outputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    case: GdnCase,
) -> tuple[torch.Tensor, torch.Tensor]:
    """与 NPU kernel 同构的 chunked benchmark：bf16 系数 + FP32 累加。

    golden 的逐 token FP64 递推不含 chunked 求解的结构误差。benchmark 必须
    复现 kernel 的实际数值结构，o/final_state 的误差量级才与 DUT 可比：
    树形 cumsum、bf16 T 逆、bf16 W/U（Cube FP32 累加）、bf16 状态镜像、
    bf16 right 舍入、FP32 状态更新，以及 o = scale × (QExp@S + APrime@vnew)
    的单次 bf16 定出。
    """

    compute_dtype = torch.float32
    q_compute = q.to(compute_dtype)
    k_compute = k.to(compute_dtype)
    v_compute = v.to(compute_dtype)
    g_compute = g.to(compute_dtype)
    beta_compute = beta.to(compute_dtype)
    output = torch.zeros(
        (case.batch, case.v_heads, case.tokens, case.value_dim),
        dtype=compute_dtype,
    )
    final_state = torch.zeros(
        (case.sequence_count, case.v_heads, case.key_dim, case.value_dim),
        dtype=compute_dtype,
    )
    head_ratio = case.v_heads // case.k_heads

    for batch_index, sequence, begin, end in sequence_ranges(case):
        for value_head in range(case.v_heads):
            key_head = value_head // head_ratio
            if initial_state is None:
                state = torch.zeros(
                    (case.key_dim, case.value_dim), dtype=compute_dtype
                )
            else:
                state = initial_state[sequence, value_head].to(compute_dtype).clone()
            for chunk_begin in range(begin, end, case.chunk_size):
                chunk_end = min(chunk_begin + case.chunk_size, end)
                rows = chunk_end - chunk_begin
                gate = _chunk_gate_cumsum(
                    g_compute[batch_index, chunk_begin:chunk_end, value_head],
                )
                energy = torch.exp(gate)
                # 与 kernel 一致：chunk 总衰减取末行 energy，行衰减走
                # energy × energyRecip 的比值形式（GateRatioSafe 的快速路径）。
                chunk_decay = energy[-1]
                row_decay = chunk_decay / energy
                beta_seg = beta_compute[batch_index, chunk_begin:chunk_end, value_head]
                k_seg = k_compute[batch_index, key_head, chunk_begin:chunk_end]
                v_seg = v_compute[batch_index, value_head, chunk_begin:chunk_end]
                q_seg = q_compute[batch_index, key_head, chunk_begin:chunk_end]

                # T = (I - L)^-1：与 kernel 前代替换等价的 FP32 求解，
                # KKT 为 bf16 操作数 + FP32 累加，ratio 用同一树形 cumsum。
                eye = torch.eye(rows, dtype=compute_dtype)
                lower = torch.tril(
                    torch.ones((rows, rows), dtype=torch.bool), diagonal=-1
                )
                inclusive = torch.tril(torch.ones((rows, rows), dtype=torch.bool))
                kkt = _low_precision_matmul(k_seg, k_seg.transpose(0, 1))
                gate_scale = torch.exp(gate[:, None] - gate[None, :])
                raw = torch.where(lower, kkt * gate_scale * beta_seg[:, None],
                                  torch.zeros_like(kkt))
                t_inverse = torch.linalg.inv(eye + raw)
                t_bf16 = _low_precision_cast(t_inverse)

                # Kbg 取负，Cube 累加直接得到 U - trueW@S；W 先定出 bf16。
                state_mirror = _low_precision_cast(state)
                kbg = _low_precision_cast(
                    -k_seg * (beta_seg * energy)[:, None]
                )
                vb = _low_precision_cast(v_seg * beta_seg[:, None])
                w = _low_precision_cast(t_bf16 @ kbg)
                v_new = _low_precision_cast(t_bf16 @ vb + w @ state_mirror)

                # right = bf16(vnew × 行衰减)；D = K^T @ right（FP32 累加）；
                # FP32 状态先按 chunk 总衰减缩放再累加 D（镜像由加法路径重制）。
                right = _low_precision_cast(v_new * row_decay[:, None])
                state = state * chunk_decay + _low_precision_matmul(
                    k_seg.transpose(0, 1), right
                )

                # o = bf16(scale × (QExp@S_mirror + APrime@vnew))：
                # APrime = QKT × ratio（含对角下三角，无 beta），QExp = q × energy。
                qkt = _low_precision_matmul(q_seg, k_seg.transpose(0, 1))
                a_prime = _low_precision_cast(
                    torch.where(inclusive, qkt * gate_scale, torch.zeros_like(qkt))
                )
                q_exp = _low_precision_cast(q_seg * energy[:, None])
                fused = q_exp @ state_mirror + a_prime @ v_new
                output[batch_index, value_head, chunk_begin:chunk_end] = (
                    _low_precision_cast(fused * case.scale)
                )
            final_state[sequence, value_head] = state

    return output, final_state


def _compute_recurrent_outputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    case: GdnCase,
    compute_dtype: torch.dtype = torch.float64,
    low_precision: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if low_precision:
        # benchmark 走 kernel 同构的 chunked 路径，不做逐 token 递推。
        return _compute_chunked_outputs(q, k, v, g, beta, initial_state, case)
    q_compute = q.to(compute_dtype)
    k_compute = k.to(compute_dtype)
    v_compute = v.to(compute_dtype)
    g_compute = g.to(compute_dtype)
    beta_compute = beta.to(compute_dtype)
    output = torch.zeros(
        (case.batch, case.v_heads, case.tokens, case.value_dim),
        dtype=compute_dtype,
    )
    final_state = torch.zeros(
        (case.sequence_count, case.v_heads, case.key_dim, case.value_dim),
        dtype=compute_dtype,
    )
    head_ratio = case.v_heads // case.k_heads

    for batch_index, sequence, begin, end in sequence_ranges(case):
        for value_head in range(case.v_heads):
            key_head = value_head // head_ratio
            if initial_state is None:
                state = torch.zeros(
                    (case.key_dim, case.value_dim), dtype=compute_dtype
                )
            else:
                state = initial_state[sequence, value_head].to(compute_dtype).clone()
            for token in range(begin, end):
                state = state * torch.exp(g_compute[batch_index, token, value_head])
                key = k_compute[batch_index, key_head, token]
                delta = v_compute[batch_index, value_head, token] - key @ state
                delta = delta * beta_compute[batch_index, token, value_head]
                state = state + torch.outer(key, delta)
                value = (
                    q_compute[batch_index, key_head, token] @ state
                ) * case.scale
                output[batch_index, value_head, token] = value
            final_state[sequence, value_head] = state

    return output, final_state


def run_golden_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    case: GdnCase,
    public_dtype: torch.dtype,
    high_precision: bool = True,
):
    """返回与融合算子同序的 3/4 个逻辑输出。

    high_precision=True  : golden，FP64 逐 token 递推 + FP64 输出；
    high_precision=False : benchmark，与 kernel 同构的 chunked 计算
                           （bf16 系数 + FP32 累加/状态，见
                           ``_compute_chunked_outputs``），输出算子契约 dtype。
    """

    compute_dtype = torch.float64 if high_precision else torch.float32
    low_precision = not high_precision
    validate_inputs(q, k, v, g, beta, case)
    q, k, beta = _fused_operands(q, k, beta, case, high_precision)
    initial_state = deterministic_initial_state(case)
    output, final_state = _compute_recurrent_outputs(
        q, k, v, g, beta, initial_state, case, compute_dtype, low_precision
    )
    g_cumsum, a = _compute_cumsum_and_a(k, g, beta, case, compute_dtype, low_precision)
    a = mask_a_contract(a, case)
    # golden：输入与算子一致，计算与输出全程 FP64；
    # benchmark：按 NPU 计算过程对齐（bf16 操作数 + FP32 累加），
    # 输出算子契约 dtype，由执行器 up-cast 后与 golden 比较。
    if not high_precision:
        output = output.to(public_dtype)
        final_state = final_state.float()
        g_cumsum = g_cumsum.float()
        a = a.to(public_dtype)
    if case.output_final_state:
        return output, final_state, g_cumsum, a
    return output, g_cumsum, a


def output_names(case: GdnCase) -> tuple[str, ...]:
    if case.output_final_state:
        return "o", "final_state", "g_cumsum", "A"
    return "o", "g_cumsum", "A"
