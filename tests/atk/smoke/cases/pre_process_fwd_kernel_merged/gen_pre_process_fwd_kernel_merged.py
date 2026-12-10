"""pre_process_fwd_kernel_merged 的 ATK 用例生成器（把算子自带的 41 条用例表冻结成 ATK 用例）。

用例来源：算子开发期冻结的 41 条用例（37 条精度 + 4 条性能），
以及 `docs/design.md` 3.2.1 的 TilingKey 清单。

- `atk_pre_process_fwd_kernel_merged.json`      ：**41 条逻辑精度用例 × 5 个固定种子 = 205 条**
  （逻辑分支/边界/变长/GVA/dtype/并行度/子区间 + 4 条用户模型 case）
- `atk_pre_process_fwd_kernel_merged_perf.json` ：4 条性能用例（用户模型 case）
- `atk_pre_process_fwd_kernel_merged_mss.json`  ：每个**可达 TilingKey** 一条精简用例（确定性/内存检测）

取值空间由 `pre_process_fwd_kernel_merged.yaml` 的 valid/invalid 声明；本文件把该空间冻结为
确定性子集（`frozen_by_gen`），`case_spec` 足额写入每个字段，不再依赖随机采样。

泛化（`atk case -f <yaml> -p gen_<op>.py -dt N`）：**下标空间没有上限**。
  · 下标 < 205：逐条复用下面的冻结表（与随包 JSON 同源，`atk case` 能复现冻结矩阵）；
  · 下标 >= 205：`general_profile()` 从一个**契约合法**的混合进制空间解码出一条新用例
    （gate 模式 × (HK, HV) × T × 分段模式；超出空间后回卷并由下标派生唯一种子）；
  · 每条用例（冻结 + 泛化）都要过 `_assert_contract()`，违反算子契约的用例不可能被产出。
  · dtype 轴：`k/w/u` 由算子契约固定 BF16（aclnn `CheckDtype` 硬校验）；gate 支持
    `fp32 / bf16`，由 YAML 的 `dtypes.values` 声明、**ATK 逐条采样后本文件如实采用**
    （不再写死覆盖，否则声明了两种 dtype 却产出同一份用例 = 假泛化）。
  · ATK 的 `-dt N` 语义是"**每个 dtype** N 条"（`atk case --help`），因此总骨架数 =
    N × (各输入 dtype 列表长度的最大值) = `-dt N` → 2N 条（gate 有 fp32/bf16 两档）。

可用 `python gen_pre_process_fwd_kernel_merged.py` 直接落地三份 JSON（不需要 ATK 环境）。
`--standard` 选择写入三份 JSON 的 `standard.acc`：默认 `cv_fused_double_benchmark`
（**CPU 双标杆**：NPU DUT + CPU 同精度对照 + CPU FP64 真值，与交付仓 `FLA_ATK` 同名标准；
阈值 5 / 1.5 / 1.5 与 `chunk_kda_fwd` / `chunk_gated_delta_rule_fwd_h` /
`chunk_gated_delta_rule_bwd_dhu` 一致）。`--standard mixed_tolerance_bm` 是按模型 dtype 判的
备选口径（需 ATK >= 26.8.8）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise
    CaseGenerator = None
    GENERATOR_REGISTRY = None
    CaseConfig = None

OP_NAME = "pre_process_fwd_kernel_merged"
ACLNN_NAME = "PreProcessFwdKernelMerged"
SOC = "ascend950"
ROUTE = "ascendc"
K_DIM = 128
V_DIM = 128
BT = 64
SEED0 = 20260818

MIXED_TOLERANCE_STANDARD = {
    # 与 CP 组兄弟算子 `chunk_delta_h_bwd_preprocess` 同口径：`hm` 是 FP32 输出，但
    # `m` 链的 `Kw@m` / h 链的 `W@h`、`Kᵀ@v_new` 的中间量按设计用**模型 dtype** 入 Cube
    # （bf16 操作数 + FP32 累加）⇒ 按模型 dtype 判精度（ATK 原生 `output_dtype_overrides`），
    # 不在 executor 里自定义指标。需要 ATK >= 26.8.8。
    "acc": {"mixed_tolerance_bm": {"output_dtype_overrides": {"0": "bf16"}}},
    "perf": "not_key",
}
MIXED_TOLERANCE_MSS_STANDARD = {
    "acc": {"mixed_tolerance_bm": {"output_dtype_overrides": {"0": "bf16"}}},
    "perf": "not_key",
    "mem": 1.1,
}

# 交付默认：CPU 双标杆（DUT + 同精度对照 vs FP64 真值）用 ATK 原生
# `cv_fused_double_benchmark`。它比"按模型 dtype 判"严得多（要求 DUT vs FP64 的小值域误差
# ≤ 2× 同精度标杆）。**当前内核（bf16 m 链）在 gk/KDA 档过不去**：m 半边只有 IEEE FP32
# 实现的 1/31~1/973 精度；要过这条判据得开 `-DPPFM_M_CHAIN_FP32=1`（板端实测代价 +55~93%，
# 见 arch35/..._common.h 与该开关的实测记录），或者用多次 bf16 MMA 模拟 fp32（尚未实现）。
DOUBLE_BENCHMARK_STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
        }
    },
    "perf": "not_key",
}
DOUBLE_BENCHMARK_MSS_STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
        }
    },
    "perf": "not_key",
    "mem": 1.1,
}

# `--standard` 的取值：交付默认（CPU 双标杆）与按模型 dtype 判的备选各一套。
STANDARD_CHOICES = {
    "mixed_tolerance_bm": (MIXED_TOLERANCE_STANDARD, MIXED_TOLERANCE_MSS_STANDARD),
    "cv_fused_double_benchmark": (DOUBLE_BENCHMARK_STANDARD, DOUBLE_BENCHMARK_MSS_STANDARD),
}
# 默认 = CPU 双标杆（`cv_fused_double_benchmark`），与交付仓 FLA_ATK 的算子同口径。
DEFAULT_STANDARD = "cv_fused_double_benchmark"

# 每个精度用例 5 个固定种子（tests/atk/README.md「正式验收用例包」要求 >= 3 个；
# 交付件按 5 个执行，把泛化用例数抬到 41 x 5 = 205 条）。
SEEDS_PER_CASE = 5

# ---------------------------------------------------------------------------
# 算子契约（`docs/api.md` §2 + aclnn `CheckDtype`/`CheckShape`）
# ---------------------------------------------------------------------------
# 泛化**不得偏离**这些约束：YAML 的 `dim_values` 是逐输入的独立列表，表达不了
# 跨输入约束（`HV % HK == 0`、`cu_seqlens` 严格递增、gate 与 shape 配套），
# 因此约束的**唯一执行点**是下面这个 `_assert_contract()`。
MODEL_DTYPE = "bf16"                                 # k/w/u：算子只收 BF16
SUPPORTED_GATE_DTYPES = ("fp32", "bf16")             # g/gk：bf16 由 aclnn 先 Cast 成 fp32
CONTRACT_B = 1
CONTRACT_K = 128
CONTRACT_V = 128
CONTRACT_CHUNK = 64


def _assert_contract(spec: dict) -> None:
    """校验一条用例是否落在算子契约内；违反即抛 `ValueError`（含违反项）。

    依据（逐条可追溯）：
      · `aclnn_pre_process_fwd_kernel_merged.cpp::CheckDtype` —— k/w/u 必须 BF16、
        g/gk 必须恰好给一个且为 FP32/BF16、hm FP32、bg/v 必须为空（DPLR 不支持）；
      · `::CheckShape` —— B==1、K==V==128、chunk_size==64、HV%HK==0、
        g [1,HV,T]、gk [1,HV,T,K]、cu_seqlens 元素数 >= 2 且严格递增、0 <= cu[i] <= T。
    """

    def bad(rule: str, detail: str) -> None:
        raise ValueError(f"用例 {spec.get('name')} 违反算子契约[{rule}]：{detail}")

    if int(spec["B"]) != CONTRACT_B:
        bad("B == 1", f"实际 B={spec['B']}（算子只收 varlen packed，B 恒为 1）")
    if int(spec["K"]) != CONTRACT_K or int(spec["V"]) != CONTRACT_V:
        bad("K == V == 128", f"实际 K={spec['K']} V={spec['V']}")
    if int(spec["chunk_size"]) != CONTRACT_CHUNK:
        bad("chunk_size == 64", f"实际 chunk_size={spec['chunk_size']}")
    HK, HV, T = int(spec["HK"]), int(spec["HV"]), int(spec["T"])
    if HK < 1 or HV < 1 or HV % HK != 0:
        bad("HK >= 1 且 HV % HK == 0", f"实际 HK={HK} HV={HV}")
    if T < 1:
        bad("T >= 1", f"实际 T={T}")
    if str(spec["dtype"]).lower() != MODEL_DTYPE:
        bad("k/w/u 固定 BF16", f"实际 dtype={spec['dtype']}")
    if str(spec["gate"]).lower() not in ("g", "gk"):
        bad("gate ∈ {g, gk}", f"实际 gate={spec['gate']}")
    if str(spec["gate_dtype"]).lower() not in SUPPORTED_GATE_DTYPES:
        bad("gate dtype ∈ {fp32, bf16}", f"实际 gate_dtype={spec['gate_dtype']}")
    cu = [int(x) for x in spec["cu_seqlens"]]
    if len(cu) < 2:
        bad("cu_seqlens 元素数 >= 2", f"实际 {cu}")
    if any(x < 0 or x > T for x in cu):
        bad("0 <= cu[i] <= T", f"实际 {cu}（T={T}）")
    if any(b <= a for a, b in zip(cu, cu[1:])):
        bad("cu_seqlens 严格递增", f"实际 {cu}")


# ---------------------------------------------------------------------------
# 泛化空间：下标 >= 冻结矩阵长度时，由这里解码出一条**新的**契约合法用例
# ---------------------------------------------------------------------------
# (HK, HV) 全部满足 HV % HK == 0；T 值覆盖 1 / 边界 / 中等 / 大窗口（上界到 65536，
# 262144 这一档已由冻结用例 PPFM-35 覆盖，放进泛化空间只会让大批量生成变得不可用）。
GENERAL_HEADS = (
    (2, 2), (4, 4), (8, 8), (16, 16), (21, 21), (32, 32),
    (2, 4), (4, 8), (8, 16), (16, 32), (2, 8), (4, 16), (2, 32), (4, 64),
    (21, 42), (21, 63),
)
GENERAL_TS = (1, 64, 129, 512, 1023, 2048, 4096, 8192, 16384, 32768, 65536)
GENERAL_SEGS = ("single", "two", "four", "eight", "uneven", "tail", "front")
GENERAL_GATES = ("g", "gk")


def _normalize_cu(candidates, total: int, *, keep_leading: bool = False) -> list:
    """把候选分段边界规整成**契约合法**的 `cu_seqlens`。

    越界值夹到 `[0, T]`、重复/乱序值丢弃、末尾补齐到 `T`、元素数不足 2 时补 `[0, T]`。
    `keep_leading=True` 保留首元素 > 0 的**子区间窗口**语义（冻结用例 PPFM-36/37 即此类）。
    """
    total = int(total)
    values: list = []
    for item in candidates:
        value = max(0, min(int(item), total))
        if not values or value > values[-1]:
            values.append(value)
    if not keep_leading and values and values[0] != 0:
        values.insert(0, 0)
    if not values:
        values = [0]
    if values[-1] != total:
        values.append(total)
    if len(values) < 2:
        values = [0, total]
    return values


def _segments(total: int, mode: str, offset: int) -> list:
    """按分段模式给出候选边界（结果一律经过 `_normalize_cu` 收敛到契约内）。"""
    total = int(total)
    if mode == "single":
        return _normalize_cu([0, total], total)
    if mode == "two":
        return _normalize_cu([0, total // 2, total], total)
    if mode == "four":
        return _normalize_cu([i * (total // 4) for i in range(5)], total)
    if mode == "eight":
        return _normalize_cu([i * (total // 8) for i in range(9)], total)
    if mode == "uneven":
        return _normalize_cu([0, total // 4, 3 * total // 4, total], total)
    if mode == "tail":
        # 子区间窗口：窗口从 T 的 3/4 处开始、结束在 T（`offset` 让不同下标错开起点）
        return _normalize_cu([total - total // 4 - offset % 16, total], total, keep_leading=True)
    if mode == "front":
        # 子区间窗口：窗口从 T/3 处开始、结束在 T
        return _normalize_cu([total // 3 + offset % 16, total], total, keep_leading=True)
    raise ValueError(f"未知分段模式：{mode}")


def general_profile(ordinal: int) -> dict:
    """`ordinal = index - len(EXPANDED)` → 一条新的契约合法用例描述。

    混合进制解码：T 为最低位（相邻下标先变窗口长度），再 (HK, HV)、分段模式、gate；
    超出空间的高位回卷（`cursor` 继续参与子区间起点错位），并由调用方按下标派生唯一种子
    ⇒ 任意大的 `-dt N` 都能产出**互不相同**且合法的用例，没有静态上限。
    """
    cursor = int(ordinal)
    total_t = GENERAL_TS[cursor % len(GENERAL_TS)]
    cursor //= len(GENERAL_TS)
    HK, HV = GENERAL_HEADS[cursor % len(GENERAL_HEADS)]
    cursor //= len(GENERAL_HEADS)
    seg = GENERAL_SEGS[cursor % len(GENERAL_SEGS)]
    cursor //= len(GENERAL_SEGS)
    gate = GENERAL_GATES[cursor % len(GENERAL_GATES)]
    cursor //= len(GENERAL_GATES)
    return dict(
        name=f"GENERAL-{int(ordinal):05d}",
        group="泛化",
        gate=gate,
        gate_dtype="fp32",                       # 兜底；正常路径用 ATK 采样的 gate dtype
        HK=HK,
        HV=HV,
        T=int(total_t),
        cu=_segments(total_t, seg, cursor),
        dtype=MODEL_DTYPE,
        note=f"泛化用例（分段={seg} / 回卷={cursor}）",
    )


def _eq_cu(total: int, seg: int) -> list[int]:
    """等长多段：`total/seg` 段，每段 `seg` 长。"""
    assert total % seg == 0, (total, seg)
    return [i * seg for i in range(total // seg + 1)]


def _p(name, gate, gate_dtype, hk, hv, t, cu, dtype="bf16", note="", group="精度"):
    """一条精度用例的描述（`t` 是**张量** T 轴长度；`cu` 给窗口/段边界）。"""
    return dict(
        name=name, group=group, gate=gate, gate_dtype=gate_dtype,
        HK=hk, HV=hv, T=int(t), cu=[int(x) for x in cu], dtype=dtype, note=note,
    )


def accuracy_profiles() -> list[dict]:
    """41 条逻辑精度用例（PPFM-01..37 + 用户模型 case PPFM-38..41）。"""
    out: list[dict] = []
    # -- 窗口规模（GDN / KDA）: T=1 / 1023 / 4096 / 8191 / 32767
    for i, t in enumerate([1, 1023, 4096, 8191, 32767]):
        out.append(_p(f"PPFM-{i+1:02d}_win_g_t{t}", "g", "fp32", 32, 32, t, [0, t], note="窗口规模/GDN"))
    for i, t in enumerate([1, 1023, 4096, 8191, 32767]):
        out.append(_p(f"PPFM-{i+6:02d}_win_gk_t{t}", "gk", "fp32", 32, 32, t, [0, t], note="窗口规模/KDA"))
    # -- 变长（2/3 段、非整除边界、单段大 T）
    out.append(_p("PPFM-11_varlen_g_2seg", "g", "fp32", 8, 8, 512, [0, 256, 512], note="变长 2 段"))
    out.append(_p("PPFM-12_varlen_g_3seg", "g", "fp32", 8, 8, 1536, [0, 512, 1024, 1536], note="变长 3 段"))
    out.append(_p("PPFM-13_varlen_g_3seg_uneven", "g", "fp32", 8, 8, 1024, [0, 64, 320, 1024], note="变长 3 段/非整除"))
    out.append(_p("PPFM-14_varlen_g_1seg_big", "g", "fp32", 8, 8, 16387, [0, 16387], note="变长 1 段/大 T"))
    out.append(_p("PPFM-15_varlen_gk_2seg", "gk", "fp32", 8, 8, 512, [0, 256, 512], note="变长 2 段"))
    out.append(_p("PPFM-16_varlen_gk_3seg", "gk", "fp32", 8, 8, 1536, [0, 512, 1024, 1536], note="变长 3 段"))
    out.append(_p("PPFM-17_varlen_gk_3seg_uneven", "gk", "fp32", 8, 8, 1024, [0, 64, 320, 1024], note="变长 3 段/非整除"))
    out.append(_p("PPFM-18_varlen_gk_1seg_big", "gk", "fp32", 8, 8, 16387, [0, 16387], note="变长 1 段/大 T"))
    # -- GVA（HK < HV，成倍数）
    out.append(_p("PPFM-19_gva_2x1", "g", "fp32", 16, 32, 2048, [0, 2048], note="GVA 2:1"))
    out.append(_p("PPFM-20_gva_3x1_odd", "g", "fp32", 21, 63, 2048, [0, 2048], note="GVA 3:1/奇数 head"))
    out.append(_p("PPFM-21_gva_4x1", "g", "fp32", 8, 32, 2048, [0, 2048], note="GVA 4:1"))
    out.append(_p("PPFM-22_gva_8x1", "g", "fp32", 4, 32, 2048, [0, 2048], note="GVA 8:1"))
    out.append(_p("PPFM-23_gva_32x1", "g", "fp32", 2, 64, 2048, [0, 2048], note="GVA 32:1"))
    out.append(_p("PPFM-24_gva_1x2_multiseg", "g", "fp32", 16, 32, 8192, _eq_cu(8192, 1024), note="变长 + GVA 1:2"))
    out.append(_p("PPFM-25_gva_1x3_big", "g", "fp32", 21, 63, 16387, [0, 16387], note="GVA 1:3/大 T"))
    # -- gate dtype 分支
    out.append(_p("PPFM-26_gate_fp32", "g", "fp32", 8, 8, 1024, [0, 1024], note="g FP32"))
    out.append(_p("PPFM-27_gate_bf16", "g", "bf16", 8, 8, 1024, [0, 1024], note="g BF16"))
    out.append(_p("PPFM-28_gk_fp32", "gk", "fp32", 8, 8, 1024, [0, 1024], note="gk FP32"))
    out.append(_p("PPFM-29_gk_bf16", "gk", "bf16", 8, 8, 1024, [0, 1024], note="gk BF16"))
    # -- 并行度（Nseq × HV）
    out.append(_p("PPFM-30_par_hv8", "g", "fp32", 8, 8, 4096, [0, 4096], note="Nseq=1 × HV=8"))
    out.append(_p("PPFM-31_par_hv16_gva", "gk", "fp32", 8, 16, 4096, [0, 4096], note="Nseq=1 × HV=16（GVA）"))
    out.append(_p("PPFM-32_par_hv32", "g", "fp32", 8, 32, 4096, [0, 4096], note="Nseq=1 × HV=32（GVA）"))
    out.append(_p("PPFM-33_par_hv64_gva", "gk", "fp32", 8, 64, 4096, [0, 4096], note="Nseq=1 × HV=64（GVA）"))
    out.append(_p("PPFM-34_par_16seg", "g", "fp32", 8, 8, 65536, _eq_cu(65536, 4096), note="Nseq=16 × HV=8"))
    out.append(_p("PPFM-35_par_64seg", "gk", "fp32", 8, 8, 262144, _eq_cu(262144, 4096), note="Nseq=64 × HV=8"))
    # -- 子区间窗口（bos > 0）
    out.append(_p("PPFM-36_subinterval_tail", "g", "fp32", 8, 8, 512, [40, 512], note="子区间 [40,512)"))
    out.append(_p("PPFM-37_subinterval_tail_gk", "gk", "fp32", 8, 8, 512, [444, 512], note="子区间 [444,512)"))
    # -- 用户模型 case：与 perf JSON 同形状，精度侧也要到位（不能只测吞吐）
    out.extend(model_profiles("acc"))
    return out


def model_profiles(tag: str) -> list[dict]:
    """4 条用户模型 case（PPFM-38..41）：精度与性能两份 JSON 共用同一组形状。

    `tag="perf"` 给出性能用例名，`tag="acc"` 给出精度侧的同形状用例名。
    """
    return [
        _p(f"PPFM-38_{tag}_kda_model", "gk", "fp32", 32, 32, 11264, [0, 11264], note="对齐 H20 model-gk"),
        _p(f"PPFM-39_{tag}_gdn_model", "g", "fp32", 32, 32, 11264, [0, 11264], note="对齐 H20 model-g"),
        _p(f"PPFM-40_{tag}_cp2_gva", "g", "fp32", 16, 32, 5632, [0, 5632], note="CP=2 窗口 + GVA"),
        _p(f"PPFM-41_{tag}_long", "g", "fp32", 32, 32, 16384, [0, 16384], note="长窗口"),
    ]


def perf_profiles() -> list[dict]:
    """4 条性能用例（PPFM-38..41，用户模型 case）。"""
    return model_profiles("perf")


def mss_profiles() -> list[dict]:
    """每个**可达 TilingKey** 一条精简用例（gate × gate dtype 的 4 个组合）。

    形状选最小可行集，只要求"能走到该 key 且内存/同步关键路径被覆盖"。
    """
    return [
        _p("MSS-gate-g-fp32", "g", "fp32", 2, 2, 256, [0, 256], note="TilingKey USE_G + gate fp32"),
        _p("MSS-gate-g-bf16", "g", "bf16", 2, 2, 256, [0, 256], note="TilingKey USE_G + gate bf16"),
        _p("MSS-gate-gk-fp32", "gk", "fp32", 2, 2, 256, [0, 256], note="TilingKey USE_GK + gate fp32"),
        _p("MSS-gate-gk-bf16", "gk", "bf16", 2, 2, 256, [0, 256], note="TilingKey USE_GK + gate bf16"),
        # 变长 + 多段（覆盖段枚举与 slot 复用）：同样最小规模
        _p("MSS-varlen-3seg", "gk", "fp32", 2, 2, 384, [0, 64, 192, 384], note="变长 3 段（段枚举/slot 复用）"),
    ]


def _spec(profile: dict, case_id: int, seed: int, gate_dtype: str | None = None) -> dict:
    """把一条用例描述展开成完整的 case_spec（写进 JSON 与 attrs）。

    `gate_dtype` 非空时覆盖描述里的值（`atk case` 路径用 ATK 采样的 dtype）；
    无论哪条路径，出口都过 `_assert_contract()`，保证用例不越出算子契约。
    """
    spec = {
        "name": profile["name"],
        "group": profile.get("group", "精度"),
        "note": profile.get("note", ""),
        "dtype": profile.get("dtype", MODEL_DTYPE),
        "B": 1,
        "HK": int(profile["HK"]),
        "HV": int(profile["HV"]),
        "T": int(profile["T"]),
        "K": K_DIM,
        "V": V_DIM,
        "chunk_size": BT,
        "gate": profile.get("gate", "g"),
        "gate_dtype": gate_dtype or profile.get("gate_dtype", "fp32"),
        "cu_seqlens": [int(x) for x in profile["cu"]],
        "op": OP_NAME,
        "case_id": case_id,
        "seed": seed,
        "route": ROUTE,
        "soc": SOC,
    }
    _assert_contract(spec)
    return spec


def _input(name, dtype, range_values, input_type="attr", shape=None, required=True):
    return {
        "name": name,
        "type": input_type,
        "required": required,
        "dtype": dtype,
        "shape": shape,
        "range_values": range_values,
        "backward": False,
        "align_32B": None,
        "outlier_values": None,
    }


def _case_payload(case_id: int, profile: dict, standard: dict, seed: int) -> dict:
    spec = _spec(profile, case_id, seed)
    HK, HV, T = spec["HK"], spec["HV"], spec["T"]
    K, V, BT = spec["K"], spec["V"], spec["chunk_size"]
    dtype, gate, gate_dtype = spec["dtype"], spec["gate"], spec["gate_dtype"]
    # ---- 声明式（direct）用例：真实算子张量 BNSD + 标量 attr ----
    # 数值由 executor 按模型同构规则重建（DUT/真值/同精度对照三路同一套），
    # 这里的 `range_values` 只作声明与自查；用例里**不放** marker 与 `case_spec` 快照，
    # 这样 YAML 的扫面改了、用例空间就跟着变（泛化的前提）。
    gate_shape = [1, HV, T] if gate == "g" else [1, HV, T, K]
    nrm = {"name": "nd", "mean": [0.0], "std": [1.0]}
    inputs = [
        _input("k", dtype, nrm, input_type="tensor", shape=[1, HK, T, K]),
        _input("w", dtype, nrm, input_type="tensor", shape=[1, HV, T, K]),
        _input("u", dtype, nrm, input_type="tensor", shape=[1, HV, T, V]),
        # `g` / `gk` 二选一：用的那个按 dtype 声明，另一个显式 null（ATK 的 optional 写法）
        _input(gate, gate_dtype, [-0.02, 0.0], input_type="tensor", shape=gate_shape),
        _input("gk" if gate == "g" else "g", gate_dtype, "null",
               input_type="tensor", shape=gate_shape, required=False),
        # 标量 attr：`cu_seqlens` 是 list，按约定用逗号分隔的 string 下发
        _input("seed", "int", spec["seed"]),
        _input("cu_seqlens", "string", ",".join(str(int(x)) for x in spec["cu_seqlens"])),
        _input("chunk_size", "int", BT),
        _input("soc", "string", spec["soc"]),
        _input("route", "string", spec["route"]),
    ]
    return {
        "id": case_id,
        "default_seed": spec["seed"],
        "name": f"{OP_NAME}_{case_id:04d}_{spec['name']}",
        "aclnn_name": ACLNN_NAME,
        "triton_name": None,
        "kernel_name": None,
        "version": "v2.1",
        "expected_error_msg": None,
        "api": "pytorch",
        "api_type": f"executor_{OP_NAME}",
        "aclnn_api_type": "aclnn_function",
        "triton_api_type": "triton_function",
        "fusion_api_type": "fusion_function",
        "fusion_mode": None,
        "dist_api_type": "dist_function",
        "kernel_api_type": "kernel_function",
        "backward": False,
        "standard": standard,
        "outputs": None,
        "inputs": inputs,
        "acl_json": "",
        "method_inputs": None,
        "tensor_input": None,
        "compute_times": None,
        "save_name": OP_NAME,
        "uuid": None,
        "downloaded": False,
        "is_boundary": False,
        "xrun_cs_name": None,
        "xrun_data": None,
        "strategy": None,
    }


def _write_json(path: Path, payloads: list) -> None:
    Path(path).write_text(json.dumps(payloads, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def expand_seeds(profiles: list[dict], n: int = SEEDS_PER_CASE) -> list[tuple]:
    """把每条逻辑用例展开成 `n` 条（不同固定种子），种子按顺序唯一分配。"""
    out: list[tuple] = []
    for profile in profiles:
        for _ in range(n):
            out.append((profile, SEED0 + len(out)))
    return out


def _emit(acc, perf, mss, out_acc: Path, out_perf: Path, out_mss: Path,
          standard: str = DEFAULT_STANDARD) -> None:
    """三份 JSON 来源不同、不能互相替代（见 tests/atk/README.md「正式验收用例包」）。"""
    acc_standard, mss_standard = STANDARD_CHOICES[standard]
    expanded = expand_seeds(acc)
    _write_json(out_acc, [_case_payload(i, p, acc_standard, s) for i, (p, s) in enumerate(expanded)])
    _write_json(out_perf, [_case_payload(i, p, acc_standard, SEED0 + i) for i, p in enumerate(perf)])
    _write_json(out_mss, [_case_payload(i, p, mss_standard, SEED0 + i) for i, p in enumerate(mss)])


# YAML 里 inputs 的**顺序**（direct contract）：ATK 按它建 `CaseConfig`，
# 生成器再按下标按 PROFILE 表逐项改写 —— 与交付仓 `chunk_kda_fwd` 的写法一致。
EXPECTED_INPUTS = ("k", "w", "u", "g", "gk", "seed", "cu_seqlens", "chunk_size", "soc", "route")
EXPANDED = expand_seeds(accuracy_profiles())          # 205 条 = 41 逻辑用例 × 5 个固定种子


def _input_name(item) -> str:
    config = item[0] if isinstance(item, list) else item
    return str(config.name)


def _requested_gate_dtype(case_config, profile: dict) -> str:
    """ATK 按 YAML 的 `dtypes.values` 给 gate 采样的 dtype（不在支持集合内则回落描述值）。

    YAML 里 gate 声明的是 `[fp32, bf16]`（算子真正支持的两档），ATK 逐条采样；
    这里**如实采用**采样结果，声明与产出因此一致（否则就是"声明两种、产出同一种"的假泛化）。
    若 ATK 没给值或给了不支持的值（例如改了 YAML），退回描述里的 dtype 而不是产出非法用例。
    """
    configs = {_input_name(item): (item[0] if isinstance(item, list) else item)
               for item in case_config.inputs}
    cfg = configs.get(str(profile.get("gate", "g")))
    got = str(getattr(cfg, "dtype", "") or "").lower()
    if got in SUPPORTED_GATE_DTYPES:
        return got
    return str(profile.get("gate_dtype", "fp32"))


def _config_for(spec: dict, name: str) -> dict:
    """算某个输入在当前用例下的声明（dtype/shape/required/range_values）。"""
    HK, HV, T = spec["HK"], spec["HV"], spec["T"]
    K, V, BT = spec["K"], spec["V"], spec["chunk_size"]
    gate, gate_dtype = spec["gate"], spec["gate_dtype"]
    nrm = {"name": "nd", "mean": [0.0], "std": [1.0]}
    gate_shape = [1, HV, T] if gate == "g" else [1, HV, T, K]
    table = {
        "k": dict(dtype=spec["dtype"], shape=[1, HK, T, K], required=True, range_values=nrm),
        "w": dict(dtype=spec["dtype"], shape=[1, HV, T, K], required=True, range_values=nrm),
        "u": dict(dtype=spec["dtype"], shape=[1, HV, T, V], required=True, range_values=nrm),
        "g": dict(dtype=gate_dtype, shape=gate_shape, required=(gate == "g"),
                  range_values=([-0.02, 0.0] if gate == "g" else "null")),
        "gk": dict(dtype=gate_dtype, shape=gate_shape, required=(gate == "gk"),
                   range_values=([-0.02, 0.0] if gate == "gk" else "null")),
        "seed": dict(dtype="int", shape=None, required=True, range_values=spec["seed"]),
        "cu_seqlens": dict(dtype="string", shape=None, required=True,
                           range_values=",".join(str(int(x)) for x in spec["cu_seqlens"])),
        "chunk_size": dict(dtype="int", shape=None, required=True, range_values=BT),
        "soc": dict(dtype="string", shape=None, required=True, range_values=spec["soc"]),
        "route": dict(dtype="string", shape=None, required=True, range_values=spec["route"]),
    }
    return table[name]


if GENERATOR_REGISTRY is not None:
    # ⚠ 注册名必须是**字面量字符串**：ATK 用正则
    #   `@GENERATOR_REGISTRY\.register\(["\'](.+?)["\']\)` 从源码里抠出注册名，
    #   写成 f-string 时正则匹配为空，ATK 的 registry 会直接 `IndexError`。
    @GENERATOR_REGISTRY.register("generator_pre_process_fwd_kernel_merged")
    class Generator(CaseGenerator):
        """ATK 的生成入口（`atk case -f <op>.yaml -p gen_<op>.py`）。

        ATK 先按 YAML 建好 `CaseConfig`，这里按**用例下标**取 PROFILE 表并逐项改写，
        于是"改 YAML 的扫面声明 / 改 PROFILE 表"就能换出新的泛化矩阵。
        """

        def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
            index = max(int(self.index) - 1, 0)
            names = [_input_name(item) for item in case_config.inputs]
            if names != list(EXPECTED_INPUTS):
                raise ValueError(
                    f"YAML inputs 与 direct contract 不一致：{names} != {list(EXPECTED_INPUTS)}")
            # 下标空间**无上限**：先服务冻结矩阵，越界后由泛化空间解码。
            # 越界不再抛 IndexError —— 测试同事要泛化多少条就产出多少条。
            if index < len(EXPANDED):
                profile, seed = EXPANDED[index]
            else:
                profile = general_profile(index - len(EXPANDED))
                seed = SEED0 + index          # 与冻结区间（SEED0..SEED0+204）不重叠
            spec = _spec(profile, index, seed,
                         gate_dtype=_requested_gate_dtype(case_config, profile))
            for item in case_config.inputs:
                cfg = item[0] if isinstance(item, list) else item
                for key, value in _config_for(spec, _input_name(item)).items():
                    setattr(cfg, key, value)
                cfg.backward = False
                cfg.align_32B = None
                cfg.outlier_values = None
            return case_config


def _smoke_case(case_id, source_id, hk, hv, gate, gate_dtype, boundaries, standard, soc):
    from smoke_manifest import atk_case, atk_input

    seed = 20261123 + source_id
    spec = dict(B=1, HK=hk, HV=hv, T=boundaries[-1], K=128, V=128,
                case_id=source_id, chunk_size=64, cu_seqlens=list(boundaries),
                dtype="bf16", gate=gate, gate_dtype=gate_dtype, group="精度",
                name=f"{OP_NAME}_guard_{source_id:04d}", note="guard200", op=OP_NAME,
                route="ascendc", seed=seed, soc=soc)
    _assert_contract(spec)
    inputs = [
        atk_input("low_precision_marker", "bf16", [0, 0], marker=True),
        atk_input("fp32_marker", "fp32", [0, 0], marker=True),
        atk_input("case_spec", "string", json.dumps(spec, ensure_ascii=False, sort_keys=True,
                                                   separators=(",", ":"))),
        atk_input("cu_seqlens", "string", ",".join(map(str, boundaries))),
    ]
    for field in ("seed", "dtype", "B", "HK", "HV", "T", "K", "V", "chunk_size",
                  "gate", "gate_dtype", "soc", "route"):
        value = spec[field]
        inputs.append(atk_input(field, "string" if isinstance(value, str) else "int", value))
    return atk_case(case_id, OP_NAME, seed, inputs, standard,
                    aclnn_name="PreProcessFwdKernelMerged", save_name=OP_NAME)


def _emit_smoke(arch, output):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from smoke_manifest import SMOKE_TARGETS, make_group, write_manifest
    from smoke_profiles import SHORT_PROFILES

    platform, soc = SMOKE_TARGETS[arch]
    short_standard = {**DOUBLE_BENCHMARK_STANDARD, "mem": 1.1}
    short = [_smoke_case(i, 111 + i, hk, hv, gate, dtype, offsets, short_standard, soc)
             for i, hk, hv, gate, dtype, offsets in SHORT_PROFILES]
    gaps = []
    for tokens in (32767, 32768, 32769):
        for gate in ("g", "gk"):
            i = len(gaps)
            row = _smoke_case(i, 10076 + i, 1, 1, gate, "fp32",
                              (0, tokens - 65, tokens), DOUBLE_BENCHMARK_STANDARD, soc)
            # The long-sequence cases were exported without optional xrun metadata.
            for field in ("uuid", "xrun_cs_name", "xrun_data"):
                del row[field]
            gaps.append(row)
    ref = f"executor_{OP_NAME}.py"
    groups = [
        make_group(f"{OP_NAME}-{platform}-prior-200", ref, "fp32", short),
        make_group(f"{OP_NAME}-{platform}-prior-gaps", ref, "fp32", gaps),
    ]
    for group in groups:
        group["reference_chain"] = "kernel"
    write_manifest(output, groups)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Materialize the frozen {OP_NAME} ATK matrix.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-arch", choices=("arch22", "arch35"))
    parser.add_argument("--perf", type=Path, default=Path(__file__).with_name(f"atk_{OP_NAME}_perf.json"))
    parser.add_argument("--mss", type=Path, default=Path(__file__).with_name(f"atk_{OP_NAME}_mss.json"))
    parser.add_argument(
        "--standard",
        choices=sorted(STANDARD_CHOICES),
        default=DEFAULT_STANDARD,
        help="写入三份 JSON 的 standard.acc；默认 cv_fused_double_benchmark（CPU 双标杆）",
    )
    parser.add_argument("--summary", action="store_true")
    parser.add_argument(
        "--check-contract",
        type=int,
        metavar="N",
        default=0,
        help="自检：校验冻结矩阵 + 前 N 条泛化用例是否满足算子契约（0 只校验冻结矩阵）",
    )
    args = parser.parse_args()
    if args.smoke_arch:
        if args.output is None or args.standard != DEFAULT_STANDARD:
            parser.error("--smoke-arch requires --output and the CPU double-benchmark standard")
        _emit_smoke(args.smoke_arch, args.output)
        return
    if args.output is None:
        args.output = Path(__file__).with_name(f"atk_{OP_NAME}.json")

    acc = accuracy_profiles()
    perf = perf_profiles()
    mss = mss_profiles()
    if args.check_contract:
        checked = 0
        for index, (profile, seed) in enumerate(EXPANDED):
            _spec(profile, index, seed)
            checked += 1
        for ordinal in range(max(int(args.check_contract), 0)):
            _spec(general_profile(ordinal), len(EXPANDED) + ordinal, SEED0 + len(EXPANDED) + ordinal)
            checked += 1
        print(f"contract self-check: {checked} cases OK "
              f"(frozen={len(EXPANDED)} general={max(int(args.check_contract), 0)})")
    _emit(acc, perf, mss, args.output, args.perf, args.mss, args.standard)
    if args.summary:
        keys = sorted({(p["gate"], p["gate_dtype"]) for p in mss})
        space = (len(GENERAL_GATES) * len(GENERAL_HEADS) * len(GENERAL_TS) * len(GENERAL_SEGS))
        print(f"logical={len(acc)} accuracy={len(acc) * SEEDS_PER_CASE} perf={len(perf)} "
              f"mss={len(mss)} tiling_keys={len(keys)} -> {keys} standard={args.standard}")
        print(f"general space={space} shapes (无上限：越界后回卷 + 唯一种子) "
              f"heads={GENERAL_HEADS} T={GENERAL_TS} segs={GENERAL_SEGS}")


if __name__ == "__main__":
    main()
