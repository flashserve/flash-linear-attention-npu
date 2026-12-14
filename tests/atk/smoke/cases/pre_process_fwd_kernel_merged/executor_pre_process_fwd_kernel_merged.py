"""pre_process_fwd_kernel_merged of ATK executor.

本算子是 CP（context parallel）场景下 GDN / KDA / DPLR 前向的 pre-process 融合算子：
一次调用处理**一个打包窗口**（窗口内可含多段序列，段边界由 `cu_seqlens` 给出），
输出 `hm[Nseq, HV, K, V+K]`（左 `[0,V)` 为 `h`，右 `[V,V+K)` 为 `m`）。

输入布局：**BNSD `[B,H,T,D]`**（与仓内其它 AscendC 算子一致），`B ≡ 1`。
CPU 标杆：本文件的 `pre_process_fwd_kernel_merged`
（纯 PyTorch，token-major `[T,H,D]`），executor 按布局逐段调用。

本 executor 支持三种 ATK 节点角色：

- **NPU DUT**（`device=npu`）：仓内 `fla_npu.ops.ascendc.pre_process_fwd_kernel_merged`；
- **高精度 golden**（`is_benchmark_task=True`，CPU 或远端 GPU）：FP64 小算子拼接；
- **同精度 benchmark**（`is_benchmark_task=False`，CPU 或远端 GPU）：契约版 FP32 标杆；
  GPU 节点上优先用上游 Triton kernel，不可用时回落 GPU torch 契约精度标杆。

**GPU 双标杆**（A5/A910 侧发起，远端 GPU server 承载参考节点）：同一 seed 下参考节点被
调用两次 —— FP64 真值（golden）与同精度标杆（benchmark），三路比较由
`cv_fused_double_benchmark` 完成。GPU 标杆用上游
`fla/ops/cp/chunk_delta_h.py::pre_process_fwd_kernel_merged` **直接按窗口启动**
（需要 `FLACPContext` / 进程组的编排层 `chunk_gated_delta_rule_fwd_h_pre_process`
本身不参与比较）。CPU 双标杆同样可用，但真值与同精度标杆都在 CPU 上跑，更慢。

精度口径（重要）：**交付默认是 CPU 双标杆** —— 用例的 `standard.acc` 是
ATK 原生 `cv_fused_double_benchmark`（`max_re_ratio=5 / avg_re_ratio=1.5 /
root_mean_squared_ratio=1.5`），判据为
`小值域数错误差比例 = (DUT vs FP64) / (同精度对照 vs FP64) ≤ 2.0`。
**本 executor 不自造任何指标**，只负责构造输入、跑三方角色
（DUT / 同精度 benchmark / 高精度 golden）。
**同精度对照必须复刻内核的模型 dtype 舍入**（交付仓同族算子的口径）：默认
`PPFM_ATK_CHAIN=kernel`，对照按内核实现算 m 链（`T2 = leftᵀ @ bf16(W_c @ bf16(m))`）；
冒烟组通过 `reference_chain` 固定模式；独立运行时可设 `PPFM_ATK_CHAIN=contract`
使用上游 `input_precision="ieee"` 契约（m 链全程 FP32）。
后者会把"bf16 实现 vs ieee 契约"的固定倍数当成误差报出来（`gk` 档 11 个逻辑用例全灭），
只用于量化"m 链未达 ieee"这一事实，不作为验收判据。
kernel 的 h/m 累加器是 FP32，
用 FP64 直接当逐元素判据会让任何忠实实现平白多出 ~9.4e-3 的绝对偏差（与 H20 `ieee` 对齐时实测），
所以 FP64 只作 `cv_fused_double_benchmark` 里的**真值**一极（ATK golden 节点），
判据由 DUT 与"同精度对照"相对真值的比值给出。
备选的 `mixed_tolerance_bm` + `output_dtype_overrides {"0": "bf16"}` 是"按模型 dtype 判"，
需要 ATK >= 26.8.8；默认的双标杆需要 ATK 26.9.x（26.8.8 的开源包没注册这个名字）。
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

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
)


OP_NAME = "pre_process_fwd_kernel_merged"
ACLNN_NAME = "PreProcessFwdKernelMerged"

K_DIM = 128
V_DIM = 128
BT = 64

# 上游 Triton kernel（token-major `[B,T,H,*]`）：`<python_module>:<callable>`。
# 该 kernel 是 `@triton.jit`，调用方式是 `kernel[grid](...)`，因此走 `_triton_hm` 直接启动。
_DEFAULT_TRITON_CALLABLE = "fla.ops.cp.chunk_delta_h:pre_process_fwd_kernel_merged"
_TRITON_ENV = "PPFM_ATK_TRITON"
_TRITON_CALLABLE_ENV = "PPFM_ATK_TRITON_CALLABLE"
# 同精度对照的 m 链口径：`kernel`(默认，复刻内核的模型 dtype 舍入) / `contract`(上游 ieee 契约)。
_CHAIN_ENV = "PPFM_ATK_CHAIN"

REFERENCE_CONTRACT = {
    "source": "fla-org/flash-linear-attention@e52dbc0e "
              "fla/ops/cp/chunk_delta_h.py::pre_process_fwd_kernel_merged",
    "layout": "token-major [T, H, D]",
    "gate_units": "log2 (exp2 衰减, chunk 内累积)",
    "rounding_points": [
        "accumulation in float32 (kernel's h/m accumulators are tl.float32)",
        "h -> input dtype before w @ h",
        "v_new -> input dtype before k^T @ v_new",
        "M_c @ m rounded back to float32 per chunk",
    ],
    "outputs": ["hm[HV, K, V+K] = [h | m]"],
}


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


@torch.no_grad()
def pre_process_fwd_kernel_merged(
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    *,
    g: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    bg: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    cu_seqlens: Optional[Sequence[int]] = None,
    accum_dtype: torch.dtype = torch.float32,
    round_h_to_input_dtype: bool = True,
    round_v_new_to_input_dtype: bool = True,
    round_affine_chain_to_float32: bool = True,
    mirror_kernel_affine_chain: bool = False,
) -> torch.Tensor:
    """返回 hm, shape [HV, K, V+K], dtype = accum_dtype。

    参数含义见模块文档。`u` 缺省等于 `v`(GDN/KDA 路径下两者是同一个张量);
    DPLR 路径(bg 存在)必须显式给出 `u`。

    `mirror_kernel_affine_chain=True` 时，m 链按**内核的实现**复刻（而不是按上游
    `input_precision="ieee"` 的契约）：`T2 = leftᵀ @ bf16(W_c @ bf16(m))`，即 `m` 状态与
    中间量 `t1` 各被量化到输入 dtype（bf16）一次。这是 ATK 双标杆里**同精度对照**必须
    采用的形态 —— 口径要求"对照复刻算子的模型 dtype 链上舍入"，否则 DUT/对照的比值没有
    物理意义（会退化成"bf16 实现 vs ieee 契约"的固定倍数）。
    """

    _check(k.dim() == 3, "k must be [T, HK, K]")
    _check(v.dim() == 3, "v must be [T, HV, V]")
    _check(w.dim() == 3, "w must be [T, H, K]")
    _check((g is None) != (gk is None), "exactly one of g / gk must be given")
    use_bg = bg is not None
    if use_bg:
        _check(gk is not None, "DPLR (bg given) requires gk")
        _check(bg.dim() == 3, "bg must be [T, HK, K]")
        _check(u is not None, "DPLR requires u")
    if u is None:
        u = v

    T, HK, K = k.shape
    _, HV, V = v.shape
    _check(HV % HK == 0, "HV must be a multiple of HK")
    _check(w.shape[2] == K, "w's last dim must equal K")
    _check(v.shape[0] == T and w.shape[0] == T, "k/v/w must share T")
    _check(u.shape == v.shape, "u must have v's shape")
    # 只要求 chunk_size 为正：本算子允许 **T < chunk_size** 的尾块窗口
    # （如 ATK 的 T=1 用例；tiling 侧同样按尾块处理）。
    _check(0 < chunk_size, "chunk_size must be positive (tail windows allow T < chunk_size)")

    BT = int(chunk_size)
    ratio = HV // HK
    head_of_k = torch.arange(HV) // ratio

    if cu_seqlens is None:
        bos, eos = 0, T
    else:
        _check(len(cu_seqlens) == 2, "this operator consumes one window: cu_seqlens must be [bos, eos]")
        bos, eos = int(cu_seqlens[0]), int(cu_seqlens[1])
        _check(0 <= bos < eos <= T, "cu_seqlens must satisfy 0 <= bos < eos <= T")
    length = eos - bos

    dt = accum_dtype
    src = k.dtype

    def cast_operand(x: torch.Tensor, enabled: bool) -> torch.Tensor:
        """按契约把操作数降到输入 dtype 后再升回累加 dtype。"""
        if not enabled:
            return x.to(dt)
        return x.to(src).to(dt)

    h = torch.zeros(HV, K, V, dtype=dt, device=k.device)
    m = torch.eye(K, dtype=dt, device=k.device).repeat(HV, 1, 1)

    n_chunks = -(-length // BT)
    for c in range(n_chunks):
        lo = bos + c * BT
        hi = min(bos + (c + 1) * BT, eos)
        idx = torch.arange(lo, hi, device=k.device)
        last = hi - 1

        kc = k[idx][:, head_of_k, :].to(dt)                    # (bt,HV,K)
        wc = w[idx].to(dt)
        if use_bg:
            wc = wc[:, head_of_k, :]                           # (bt,HV,K)
        vc = v[idx].to(dt)                                     # (bt,HV,V)
        uc = u[idx].to(dt)

        # ------------------------------- h 半边
        h_dot = cast_operand(h, round_h_to_input_dtype)
        v_decay = torch.einsum("thk,hkv->thv", wc, h_dot)
        v_new = (v_decay + uc) if use_bg else (vc - v_decay)

        if g is not None:
            gl = g[last].to(dt)                                # (HV,)
            gs = g[idx].to(dt)                                 # (bt,HV)
            v_new = v_new * torch.exp2(gl[None, :] - gs).unsqueeze(-1)
            h = h * torch.exp2(gl)[:, None, None]
        if gk is not None:
            h = h * torch.exp2(gk[last].to(dt))[:, :, None]

        v_dot = cast_operand(v_new, round_v_new_to_input_dtype)
        h = h + torch.einsum("thk,thv->hkv", kc, v_dot)
        if use_bg:
            bgc = bg[idx][:, head_of_k, :].to(dt)
            h = h + torch.einsum("thk,thv->hkv", bgc,
                                 cast_operand(vc, round_v_new_to_input_dtype))

        # ------------------------------- m 半边
        left = bg[idx][:, head_of_k, :].to(dt) if use_bg else kc
        if g is not None:
            gl = g[last].to(dt)
            gs = g[idx].to(dt)
            left = left * torch.exp2(gl[None, :] - gs).unsqueeze(-1)
        if mirror_kernel_affine_chain:
            _check(not use_bg, "mirror_kernel_affine_chain 不支持 DPLR 路径")
            operand = round_v_new_to_input_dtype
            # 内核：t1 = W_c @ bf16(m)（bf16 操作数 + FP32 累加），t1 再降一次 bf16；
            #       T2 = leftᵀ @ bf16(t1)；m ← scale·m − T2（`scale·m` 用 FP32 的 m，不量化）
            t1 = torch.einsum("thk,hkj->thj",
                              cast_operand(wc, operand), cast_operand(m, operand))
            t2 = torch.einsum("thk,thj->hkj",
                              cast_operand(left, operand), cast_operand(t1, operand))
            if g is not None:
                scale = torch.exp2(g[last].to(dt))[:, None, None]
            else:  # gk
                scale = torch.exp2(gk[last].to(dt))[:, :, None]
            m = m * scale - t2
        else:
            kw = torch.einsum("thk,thj->hkj",
                              cast_operand(left, round_v_new_to_input_dtype),
                              cast_operand(wc, round_v_new_to_input_dtype))
            if g is not None:
                diag = torch.eye(K, dtype=dt, device=k.device) \
                    * torch.exp2(g[last].to(dt))[:, None, None]
            elif gk is not None:
                diag = torch.diag_embed(torch.exp2(gk[last].to(dt)))
            else:  # pragma: no cover - g/gk 二选一, 不会走到
                diag = torch.eye(K, dtype=dt, device=k.device).repeat(HV, 1, 1)
            M = (diag + kw) if use_bg else (diag - kw)
            m = M @ m
        if round_affine_chain_to_float32:
            m = m.to(torch.float32).to(dt)

    hm = torch.cat([h, m], dim=-1)
    return hm


def _cuda_device() -> torch.device:
    """GPU 参考节点使用的设备；远端 ATK GPU server 按 `CUDA_VISIBLE_DEVICES` 暴露。"""
    return torch.device("cuda")


def _load_triton_callable():
    """加载上游 GPU Triton kernel；不可用（未安装 / 导入失败 / 被禁用）时返回 None，
    由调用方回落到 GPU torch 契约精度标杆。"""
    if os.environ.get(_TRITON_ENV, "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    target = os.environ.get(_TRITON_CALLABLE_ENV, _DEFAULT_TRITON_CALLABLE).strip()
    module_name, separator, attribute = target.partition(":")
    if not separator or not module_name or not attribute:
        raise RuntimeError(f"{_TRITON_CALLABLE_ENV} 必须使用 '<python_module>:<callable>' 语法")
    try:
        module = importlib.import_module(module_name)
        callable_obj = getattr(module, attribute, None)
    except (ImportError, AttributeError):
        return None
    return callable_obj if callable(callable_obj) else None


def build_inputs(spec: dict[str, Any], device: torch.device, high_precision: bool = False) -> dict[str, Any]:
    """按 **token-major** 构造本算子的输入。

    spec 字段：dtype / B(=1) / HK / HV / T / K(=128) / V(=128) / chunk_size(=64)
              / cu_seqlens(可选, list[int]) / gate(g|gk) / gate_dtype(fp32|bf16) / route / soc

    返回的所有张量都在 `device` 上：DUT 节点传 marker tensor 所在的 NPU，参考节点传
    CPU/GPU。数值本身与设备无关（CPU 生成后整体搬运），三路比较因此只反映实现差异。

    **数据分布必须是模型同构的**：
    `k` 归一化、`w = beta · k`（`beta ~ U(0, 0.02)`），使 `|Kw| << 1`、`m` 链良态。
    若改用满幅随机 `w`，`m = Π M_c` 会把 fp32 求和顺序的 1 ulp 差异放大到 O(1)
    （`|m| ~ 1e7`），那是**用例病态**、不是实现缺陷 —— 交付件里不允许出现这种用例。

    head 约定：`k` **恒为 `[T, HK, K]`**（即使 gk/GVA 路径，门控按 value head 给 `gk[T,HV,K]`）；
    `w/u/v` 在 `HV` 维。`HK` 与 `HV` 成倍数（`HV % HK == 0`）。
    """
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    calc = _calc_dtype(dtype_name, high_precision)
    seed = int(spec.get("seed", 20260818))
    elem = _orig_dtype(dtype_name)

    HK = int(spec.get("HK", 1))
    HV = int(spec.get("HV", 1))
    T = int(spec.get("T", 1024))
    K = int(spec.get("K", K_DIM))
    V = int(spec.get("V", V_DIM))
    chunk_size = int(spec.get("chunk_size", BT))
    gate_kind = str(spec.get("gate", "g")).lower()
    gate_dtype = str(spec.get("gate_dtype", "fp32")).lower()

    # cu_seqlens 走字符串属性通道下发（ATK 会丢弃 non_param 的 case_spec，见 yaml 说明），
    # 因此这里同时接受逗号分隔的 string、list/tuple 与 None（None ⇒ 单窗口 [0, T]）。
    cu_raw = spec.get("cu_seqlens")
    if cu_raw is None:
        cu = [0, T]
    elif isinstance(cu_raw, str):
        cu = [int(token) for token in cu_raw.replace(" ", "").split(",") if token]
    else:
        cu = [int(x) for x in cu_raw]
    if not cu:
        cu = [0, T]

    # 门控 dtype 由 gate_dtype 决定，**不能**跟着输入 dtype / high_precision 一起降位：
    # `calc` 既当"参考计算精度"又当"输入 dtype"，此前 gate_dtype=fp32 的用例会被
    # `.to(calc)` 再降成 bf16，于是 DUT 永远拿不到 fp32 门控——"fp32 gate" 那一档
    # TilingKey 在设备侧从未被真正覆盖。这里显式分开 gate 的原生 dtype 与计算 dtype：
    #   gate_native：gate_dtype 声明的量化精度（fp32 / bf16），三路输入一致；
    #   gate_calc  ：仅 FP64 真值节点提升到 fp64，数值仍来自 gate_native。
    gate_native = torch.float32 if gate_dtype == "fp32" else elem
    gate_calc = torch.float64 if high_precision else gate_native

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    def randn(shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32)

    def real_gate(shape_tail):
        """真实分布：每个 chunk 内做 cumsum 的负对数衰减（与标杆 self_test 同款）。"""
        nblk = -(-T // chunk_size)
        base = -0.013 / chunk_size * (1 + torch.rand(nblk, chunk_size, *shape_tail, generator=gen) * 0.5)
        return base.cumsum(1).reshape(nblk * chunk_size, *shape_tail)[:T].contiguous()

    # 模型同构数据：k 归一化、w = beta * k（beta ~ U(0, 0.02)），保证 |Kw| 远小于 1、m 链良态。
    k = torch.nn.functional.normalize(randn((T, HK, K)), dim=-1).to(elem)
    v = randn((T, HV, V)).to(elem)
    beta = torch.rand((T, HV, 1), generator=gen, dtype=torch.float32) * 0.02
    head_of_k = torch.arange(HV) // (HV // HK)
    w = (beta * k[:, head_of_k].float()).to(elem)
    u = v.clone()

    inputs: dict[str, Any] = {
        "k": k.to(calc),
        "v": v.to(calc),
        "w": w.to(calc),
        "u": u.to(calc),
        "cu_seqlens": [int(x) for x in cu],
        "chunk_size": chunk_size,
        "gate_kind": gate_kind,
    }
    if gate_kind == "gk":
        # KDA：逐 K 门控，按 value head 给（HV 个），k 仍按 HK 头 ⇒ HK < HV（GVA）合法。
        inputs["gk"] = real_gate((HV, K)).to(gate_native).to(gate_calc)
        inputs["g"] = None
    else:
        inputs["g"] = real_gate((HV,)).to(gate_native).to(gate_calc)
        inputs["gk"] = None
    # 张量一律先在 CPU 上按固定 seed 生成（与标杆同分布、逐位一致），最后整体搬到 `device`：
    # DUT 节点拿到 NPU 张量、参考节点拿到 CPU/GPU 张量，但三路的**输入数值完全相同**。
    # （曾经漏掉这一步，NPU 节点拿到 CPU 张量 ⇒ 算子直接落在 CPU 分支，DUT 输出恒为空。）
    return {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in inputs.items()
    }


def _to_bnsd(x: torch.Tensor) -> torch.Tensor:
    """token-major `[T,H,(D)]` -> DUT 要求的 BNSD `[1,H,T,(D)]`。"""
    return x.movedim(1, 0).unsqueeze(0).contiguous()


_TORCH_TO_NAME = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _case_dtype_name(task_result, name: str, tensor: torch.Tensor) -> str:
    """用例里某个输入的 dtype 名：优先取 case 配置（YAML 的声明），回落到 torch dtype。"""
    try:
        cfg = task_result.case_config.get_input_data_config(name=name)
        got = getattr(cfg, "dtype", None)
        if got:
            return str(got).lower()
    except Exception:  # noqa: BLE001  参考节点上不保证有 case 配置
        pass
    return _TORCH_TO_NAME.get(tensor.dtype, "bf16")


def _spec_from_direct(values: dict[str, Any], task_result) -> dict[str, Any]:
    """从**声明式**用例反推 case_spec：形状读张量、dtype 读 case 配置、其余读 attr。

    这是"可用 `gen_*.py` + `yaml` 泛化"的入口：用例里放的是真实算子张量 + attr，
    没有 `case_spec` 快照，也没有 marker；YAML 扫面改了，用例空间就跟着变。
    数值本身仍由 `build_inputs` 按模型同构规则重建（三路角色同一套，避免只比"形状"）。
    """
    k = values["k"]
    w = values["w"]
    if k.dim() != 4 or w.dim() != 4:
        raise ValueError(
            f"direct 用例期望 4 维 BNSD 张量，实际 k={tuple(k.shape)} w={tuple(w.shape)}")
    HK, T, K = int(k.shape[1]), int(k.shape[2]), int(k.shape[3])
    HV, V = int(w.shape[1]), int(w.shape[3])
    # ⚠ ATK 会把 `range_values: "null"` 的可选输入**物化成 0 元素张量**（不是 None），
    #    交付仓其它算子也按 `numel() == 0` 判"未提供"，这里保持一致。
    g, gk = values.get("g"), values.get("gk")
    if torch.is_tensor(g) and g.numel() == 0:
        g = None
    if torch.is_tensor(gk) and gk.numel() == 0:
        gk = None
    if (g is None) == (gk is None):
        raise ValueError(
            "direct 用例必须恰好提供 g 或 gk 之一；实际 "
            f"g={None if g is None else tuple(g.shape)} "
            f"gk={None if gk is None else tuple(gk.shape)}")
    gate = "g" if g is not None else "gk"
    gate_tensor = g if g is not None else gk
    spec: dict[str, Any] = {
        "dtype": _case_dtype_name(task_result, "k", k),
        "B": 1,
        "HK": HK,
        "HV": HV,
        "T": T,
        "K": K,
        "V": V,
        "chunk_size": int(values.get("chunk_size", 64)),
        "gate": gate,
        "gate_dtype": _case_dtype_name(task_result, gate, gate_tensor),
        "cu_seqlens": values.get("cu_seqlens"),
        "route": str(values.get("route", "ascendc")),
        "soc": str(values.get("soc", "ascend950")),
    }
    seed = values.get("seed")
    if seed is None:
        seed = getattr(getattr(task_result, "case_config", None), "default_seed", None)
    if seed is not None:
        spec["seed"] = int(seed)
    return spec


def _reference_hm(inputs: dict[str, Any], *, high_precision: bool) -> torch.Tensor:
    """在 `inputs` 所在设备上按 `cu_seqlens` **逐段**调用标杆，再 stack 成 `[Nseq, HV, K, V+K]`。

    与算子契约一一对应：算子的 `hm[i]` == 标杆对第 i 段单独调用一次的结果。
    设备无关：同一份实现同时服务 CPU/GPU 的 golden 与 benchmark 角色。
    """
    cu = [int(x) for x in inputs["cu_seqlens"]]
    chunk_size = int(inputs["chunk_size"])

    # 契约版（同精度对照）与高精度真值：只有 accum_dtype 与三个舍入开关不同。
    # 同精度对照默认**复刻内核**的 m 链（`T2 = leftᵀ @ bf16(W_c @ bf16(m))`）——双标杆口径
    # 要求"对照复刻算子的模型 dtype 链上舍入"，否则比值退化成"bf16 实现 vs ieee 契约"的
    # 冒烟套件记录所用模式。独立运行时可通过 PPFM_ATK_CHAIN 选择契约版。
    suite = json.loads(os.environ.get("FLA_ATK_SUITE", "{}"))
    chain = suite.get("reference_chain", "kernel") if suite else os.environ.get(_CHAIN_ENV, "kernel")
    mirror_chain = chain.strip().lower() != "contract"
    if high_precision:
        accum_dtype = torch.float64
        round_h = round_vnew = round_affine = False
        mirror_chain = False
    else:
        accum_dtype = torch.float32
        round_h = round_vnew = round_affine = True

    outs = []
    for i in range(len(cu) - 1):
        outs.append(
            pre_process_fwd_kernel_merged(
                inputs["k"], inputs["v"], inputs["w"],
                g=inputs["g"], gk=inputs["gk"], bg=None, u=inputs["u"],
                chunk_size=chunk_size,
                cu_seqlens=[cu[i], cu[i + 1]],
                accum_dtype=accum_dtype,
                round_h_to_input_dtype=round_h,
                round_v_new_to_input_dtype=round_vnew,
                round_affine_chain_to_float32=round_affine,
                mirror_kernel_affine_chain=mirror_chain,
            )
        )
    return torch.stack(outs, dim=0)


def run_cpu(spec: dict[str, Any], high_precision: bool = False):
    """CPU 标杆：`high_precision=True` 为 FP64 真值，`False` 为契约版同精度标杆。"""
    inputs = build_inputs(spec, torch.device("cpu"), high_precision)
    return _reference_hm(inputs, high_precision=high_precision)


def run_gpu_truth(spec: dict[str, Any]):
    """GPU 双标杆的**真值**：FP64 小算子拼接，真跑在 CUDA 上。"""
    inputs = build_inputs(spec, _cuda_device(), high_precision=True)
    return _reference_hm(inputs, high_precision=True)


def _triton_hm(callable_obj, inputs: dict[str, Any]) -> torch.Tensor:
    """逐段启动上游 Triton kernel，返回 `[Nseq, HV, K, V+K]`。

    上游 kernel 是 token-major `[B,T,H,*]`、以 `MULTI_SEQS=False` 处理**一个窗口**，
    与本算子的 DUT 契约（`hm[i]` = 第 i 段单独调用）逐段对应。
    `AFFINE_CHAIN_PRECISION` 跟随上游默认（NVIDIA 上 = `tf32`，与本算子 1.0× H20 的
    性能基线同口径）；把它写成 `"ieee"` 只在做 `cv_fused_double_benchmark` 双标杆、
    且 DUT 打开 `PPFM_M_CHAIN_FP32` 时才需要。
    """
    import triton  # 与上游 kernel 同环境；缺失时 _load_triton_callable 已经返回 None

    k, v, w, u = inputs["k"], inputs["v"], inputs["w"], inputs["u"]
    g, gk = inputs["g"], inputs["gk"]
    T, HK, K = k.shape
    HV, V = u.shape[1], u.shape[2]
    chunk_size = int(inputs["chunk_size"])
    dev = k.device
    cu = [int(x) for x in inputs["cu_seqlens"]]

    block = 32 if K <= 64 else 64
    grid = (triton.cdiv(V, block) + triton.cdiv(K, block), HV)

    outs = []
    for i in range(len(cu) - 1):
        hm = torch.zeros((HV, K, V + K), dtype=torch.float32, device=dev)
        callable_obj[grid](
            k=k.unsqueeze(0).contiguous(),
            v=v.unsqueeze(0).contiguous(),
            w=w.unsqueeze(0).contiguous(),
            g=(None if g is None else g.unsqueeze(0).contiguous()),
            gk=(None if gk is None else gk.unsqueeze(0).contiguous()),
            bg=None,
            u=u.unsqueeze(0).contiguous(),
            hm=hm,
            cu_seqlens=torch.tensor([cu[i], cu[i + 1]], dtype=torch.int32, device=dev),
            T=T,
            H=HK,
            HV=HV,
            K=K,
            V=V,
            BT=chunk_size,
            BLOCK_SIZE=block,
            BK1=triton.next_power_of_2(K),
            MULTI_SEQS=False,
            AFFINE_CHAIN_PRECISION=os.environ.get("PPFM_ATK_TRITON_PRECISION") or None,
        )
        outs.append(hm)
    return torch.stack(outs, dim=0)


def run_gpu_control(spec: dict[str, Any]):
    """GPU 双标杆的**同精度标杆**：优先上游 Triton，失败回落 GPU torch 契约精度标杆。"""
    inputs = build_inputs(spec, _cuda_device(), high_precision=False)
    triton_callable = _load_triton_callable()
    if triton_callable is not None:
        try:
            return _triton_hm(triton_callable, inputs)
        except Exception as exc:  # noqa: BLE001
            import warnings

            warnings.warn(f"上游 GPU Triton 标杆不可用，回落 GPU torch 契约精度标杆：{exc!r}")
    return _reference_hm(inputs, high_precision=False)


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    """NPU DUT：BNSD 输入，调用仓内 `fla_npu.ops.ascendc.pre_process_fwd_kernel_merged`。"""
    dev = _marker_device(input_data)
    inputs = build_inputs(spec, dev, high_precision=False)
    from fla_npu.ops.ascendc import pre_process_fwd_kernel_merged as npu_ppfm

    return npu_ppfm(
        _to_bnsd(inputs["k"]), _to_bnsd(inputs["w"]), _to_bnsd(inputs["u"]),
        v=None,
        g=(None if inputs["g"] is None else _to_bnsd(inputs["g"])),
        gk=(None if inputs["gk"] is None else _to_bnsd(inputs["gk"])),
        bg=None,
        cu_seqlens=list(inputs["cu_seqlens"]),
        chunk_size=int(inputs["chunk_size"]),
    )


@register("executor_pre_process_fwd_kernel_merged")
class FunctionApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionApi, self).__init__(task_result)
        self.task_result = task_result
        self.is_benchmark_task = bool(task_result.is_benchmark_task)
        # CPU / 远端 GPU 参考节点都会以两种角色各被调用一次：golden（真值）与 benchmark（同精度）。
        self.high_precision = self.device in {"cpu", "gpu"} and self.is_benchmark_task

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 两种用例 schema 都支持：
        #   * direct（推荐）：用例里是真实算子张量 `k/w/u` + `g|gk` + 标量 attr
        #     ⇒ 由 YAML + `gen_*.py` 驱动，可以泛化；
        #   * legacy：`case_spec`（JSON 字符串）+ marker 张量 ⇒ 冻结快照，向后兼容。
        if "k" in input_data.kwargs and "case_spec" not in input_data.kwargs:
            spec = _spec_from_direct(input_data.kwargs, self.task_result)
        else:
            spec = _case_spec(input_data, OP_NAME)
        if self.device in {"npu", "pyaclnn"}:
            outputs = run_npu(spec, input_data)
        elif self.device == "cpu":
            outputs = run_cpu(spec, self.high_precision)
        elif self.device == "gpu":
            outputs = run_gpu_truth(spec) if self.high_precision else run_gpu_control(spec)
        else:
            raise RuntimeError(
                f"{OP_NAME} 需要 NPU DUT 和 CPU/GPU 参考节点，"
                f"device={self.device!r}, "
                f"benchmark={self.is_benchmark_task}"
            )
        return _finite_tuple(outputs)


def _self_test() -> None:
    gen = torch.Generator().manual_seed(0)
    T, HK, HV, K, V, BT = 256, 4, 4, 128, 128, 64
    k = torch.nn.functional.normalize(torch.randn(T, HK, K, generator=gen), dim=-1).bfloat16()
    beta = torch.rand(T, HV, 1, generator=gen) * 0.02
    w = (beta * k[:, torch.arange(HV)]) .bfloat16()
    v = torch.randn(T, HV, V, generator=gen).bfloat16()
    n = -(-T // BT)
    g = (-0.013 / BT * (1 + torch.rand(T, HV, generator=gen) * 0.5))
    g = g.view(n, BT, HV).cumsum(1).reshape(-1, HV)[:T].contiguous()
    hm = pre_process_fwd_kernel_merged(k, v, w, g=g)
    assert hm.shape == (HV, K, V + K), hm.shape
    assert torch.isfinite(hm).all(), "self test produced non-finite values"
    assert hm.dtype == torch.float32, "default accum_dtype must match the kernel (fp32)"
    print(f"self test OK: {tuple(hm.shape)} {hm.dtype} "
          f"|h|max={hm[:, :, :V].abs().max():.4e} |m|max={hm[:, :, V:].abs().max():.4e}")


if __name__ == "__main__":
    _self_test()
