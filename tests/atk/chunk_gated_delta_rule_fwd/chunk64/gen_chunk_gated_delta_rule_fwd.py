"""chunk_gated_delta_rule_fwd（chunk64 融合入口）的 ATK 用例生成器。

所有用例使用自然指数，覆盖 L2Norm 和 beta sigmoid 的四种组合。
与 `chunk_kda_fwd` 一样直接写真实算子张量与属性，不使用 marker tensor 或
序列化的 case_spec。四个产物：

- `atk_chunk_gated_delta_rule_fwd.json`：263 条精度用例（全部 bf16、
  chunk64/V128），覆盖 layout × scenario × 定长/变长 × 状态开关 × 头组合
  × 链长（T=1..131072，最长 2048 chunk）。三个组共用同一骨架，但
  core/state/heads 的长度集合按组轮换，组间差异是结构性的，不只是换种子。末尾追加 4 条长序列。
- `atk_chunk_gated_delta_rule_fwd_dc.json`：50 条确定性用例，覆盖 T=1..8192。
- `atk_chunk_gated_delta_rule_fwd_mss.json`：每个 (chunk, V) 一条，带初态与
  终态，用于确定性/内存检测。
- `atk_chunk_gated_delta_rule_fwd_perf.json`：20 条模型级代表用例（含对齐
  model.csv 的推理/训练形状），仅看性能与显存。

输入契约有两种输出模式：

- 默认 `--inputs extended`：21 项，q/k/v/g/beta + 11 个公开 attr + 10 个扩展
  attr（use_exp2、use_qk_l2norm_in_kernel、…、layout），与上游 executor 的
  新契约一致；
- `--inputs legacy`：11 项，只保留本仓 `chunk_gated_delta_rule_fwd.yaml`
  声明的字段，供旧版 ATK 执行器使用。

所有 shape 按公开张量排列给出（q/k: `[B,Hk,T,128]`，v: `[B,Hv,T,V]`，
g/beta: `[B,T,Hv]`）；布局差异由 `layout` 属性表达，由 executor 负责转置。
"""

from __future__ import annotations

import argparse
import json
import math
import random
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


OP_NAME = "chunk_gated_delta_rule_fwd"
ACLNN_NAME = "ChunkGatedDeltaRuleFwd"
SEED_BASE = 20260701
K_DIM = 128
SCALE = 1.0 / math.sqrt(K_DIM)

DTYPES = ("bf16",)
# 三个组共用骨架；core/state/heads 的长度集合按组轮换，组间是结构差异。
PROFILE_GROUPS = 3
LAYOUTS = ("BNSD", "BSND", "NTD", "TND")
SCENARIOS = (
    "dense",
    "varlen",
    "state_initial_final",
    "state_initial_only",
    "state_zero_final",
)
# 本分支的 sparse key64 路径只支持 chunk_size=64、V=128。
CHUNK_V_SLOTS = ((64, 128),)
HEAD_PROFILES = (
    (1, 1),
    (1, 2),
    (1, 4),
    (2, 4),
    (4, 4),
    (4, 8),
    (8, 8),
    (8, 32),
    (16, 16),
    (16, 32),
    (32, 32),
    (4, 16),
)
TOKEN_BOUNDARIES = (1, 63, 64, 65, 127, 128, 129, 255, 256, 257)
# 按组轮换的长度集合：组间同一 ordinal 的用例形状不同，扩大链长覆盖。
CORE_T_SETS = ((65, 129, 255, 1024), (512, 768, 1536, 2048), (66, 130, 257, 4096))
STATE_T_PAIRS = ((65, 129), (129, 255), (255, 513))
HEAD_T_SETS = ((64, 65, 129, 256), (256, 512, 1024, 2048), (65, 127, 257, 1025))

STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
        }
    },
    "perf": "not_key",
}
MSS_STANDARD = {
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
# 与仓内其它算子一致：三个套件共用同一份 acc 判定。
PERF_STANDARD = MSS_STANDARD

# 扩展属性顺序与上游 executor 的 21 项契约一致。
EXTENDED_ATTRS = (
    "use_exp2",
    "use_qk_l2norm_in_kernel",
    "use_beta_sigmoid_in_kernel",
    "allow_neg_eigval",
    "use_gate_in_kernel",
    "disable_recompute",
    "return_intermediate_states",
    "state_v_first",
    "output_final_state",
    "layout",
)
BOOL_ATTRS = (
    "is_varlen",
    "use_exp2",
    "use_qk_l2norm_in_kernel",
    "use_beta_sigmoid_in_kernel",
    "allow_neg_eigval",
    "use_gate_in_kernel",
    "disable_recompute",
    "return_intermediate_states",
    "state_v_first",
    "output_final_state",
)



def _split_cu(total: int, count: int, seed: int) -> list[int]:
    total = int(total)
    count = max(1, min(int(count), total))
    if count <= 1:
        return [0, total]
    rng = random.Random(int(seed))
    cuts = sorted(rng.sample(range(1, total), count - 1))
    return [0, *cuts, total]


def _cu_spec(cu: list[int] | None) -> str:
    if cu is None:
        return "none"
    return ",".join(str(int(value)) for value in cu)


def _varlen_plan(total: int, mode: str, seed: int) -> tuple[int, list[int]]:
    """Return (sequence_count, cu_seqlens) for the varlen shapes."""

    total = int(total)
    if mode == "single" or total <= 1:
        return 1, [0, total]
    if mode == "balanced":
        count = min(4, max(2, total))
        return count, _split_cu(total, count, seed)
    if mode == "short_front":
        # 第一条序列只有 1 个 token，覆盖极短序列的状态路径。
        count = min(3, max(2, total))
        rest_cu = _split_cu(total - 1, count - 1, seed)
        cu = [0, 1] + [offset + 1 for offset in rest_cu[1:]]
        return len(cu) - 1, cu
    raise ValueError(f"unsupported varlen mode: {mode}")


def _base_spec(
    dtype: str,
    label: str,
    *,
    layout: str,
    scenario: str,
    B: int,
    HK: int,
    HV: int,
    T: int,
    V: int,
    chunk_size: int,
    is_varlen: bool,
    cu: list[int] | None,
    seed: int,
    ordinal: int,
) -> dict:
    # 长链下 [-1,1] 门控的全局随机游走（σ_end=0.577√T）会让 exp(漂移) 溢出
    # fp32（上限 e^88.7，T≳1万时必然越过）。振幅按 14/√T 封顶，把全局漂移
    # 稳定在 σ≈8（与 T=255 的现有用例相当），T≤196 保持原 [-1,1] 不变。
    g_amplitude = min(1.0, 14.0 / math.sqrt(T))
    return {
        "label": label,
        "dtype": dtype,
        "layout": layout,
        "scenario": scenario,
        "B": B,
        "HK": HK,
        "HV": HV,
        "T": T,
        "K": K_DIM,
        "V": V,
        "chunk_size": chunk_size,
        "is_varlen": is_varlen,
        "cu": cu,
        "seed": seed,
        "g_range": [-g_amplitude, g_amplitude],
        "beta_range": [-1.0, 1.0],
        "use_exp2": False,
        "use_qk_l2norm_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
        "allow_neg_eigval": ordinal % 5 == 0,
        # 本算子不提供 A_log/dt_bias 输入，门控必须已在图外完成。
        "use_gate_in_kernel": False,
        "disable_recompute": ordinal % 3 == 1,
        "return_intermediate_states": ordinal % 2 == 1,
        "state_v_first": ordinal % 2 == 0,
        "output_final_state": scenario in {"state_initial_final", "state_zero_final"},
    }


def _validate_spec(spec: dict) -> None:
    if spec["dtype"] not in DTYPES:
        raise ValueError(f"unsupported dtype: {spec['dtype']}")
    if spec["layout"] not in LAYOUTS:
        raise ValueError(f"unsupported layout: {spec['layout']}")
    if spec["scenario"] not in SCENARIOS:
        raise ValueError(f"unsupported scenario: {spec['scenario']}")
    if spec["chunk_size"] != 64:
        raise ValueError(f"unsupported chunk_size: {spec['chunk_size']}")
    if spec["V"] != 128:
        raise ValueError(f"unsupported V: {spec['V']}")
    if spec["use_exp2"]:
        raise ValueError("chunk64 sparse requires use_exp2=False")
    if not 0 < spec["HK"] <= spec["HV"]:
        raise ValueError(f"invalid head relation: Hk={spec['HK']}, Hv={spec['HV']}")
    if spec["HV"] % spec["HK"] != 0:
        raise ValueError("Hv must be a multiple of Hk")
    if spec["B"] <= 0 or spec["T"] <= 0:
        raise ValueError("B and T must be positive")
    if spec["is_varlen"]:
        if spec["B"] != 1:
            raise ValueError("varlen requires B=1")
        cu = spec["cu"]
        if cu is None or len(cu) < 2 or cu[0] != 0 or cu[-1] != spec["T"]:
            raise ValueError(f"invalid cu_seqlens: {cu}")
        if any(left > right for left, right in zip(cu, cu[1:])):
            raise ValueError(f"non-monotonic cu_seqlens: {cu}")
    elif spec["cu"] is not None:
        raise ValueError("dense case must not carry cu_seqlens")
    if spec["scenario"] == "dense" and spec["is_varlen"]:
        raise ValueError("scenario=dense must be dense")
    if spec["scenario"] == "varlen" and not spec["is_varlen"]:
        raise ValueError("scenario=varlen requires is_varlen")


def _build_core(dtype: str, group: int = 0) -> list[dict]:
    """4 layout × 5 scenario × 3 (chunk,V) = 60 条/dtype。"""

    profiles = []
    pairs = [(layout, scenario) for layout in LAYOUTS for scenario in SCENARIOS]
    for pair_index, (layout, scenario) in enumerate(pairs):
        for slot_index, (chunk_size, v_dim) in enumerate(CHUNK_V_SLOTS):
            ordinal = pair_index * len(CHUNK_V_SLOTS) + slot_index
            hk, hv = HEAD_PROFILES[ordinal % len(HEAD_PROFILES)]
            is_varlen = scenario == "varlen" or (
                scenario.startswith("state_") and ordinal % 2 == 0
            )
            total_t = CORE_T_SETS[group % len(CORE_T_SETS)][ordinal % 4]
            cu = None
            if is_varlen:
                _, cu = _varlen_plan(total_t, "balanced", SEED_BASE + ordinal)
            profiles.append(
                _base_spec(
                    dtype,
                    f"core_{layout.lower()}_{scenario}_c{chunk_size}_v{v_dim}",
                    layout=layout,
                    scenario=scenario,
                    B=1 if is_varlen else 1 + ordinal % 2,
                    HK=hk,
                    HV=hv,
                    T=total_t,
                    V=v_dim,
                    chunk_size=chunk_size,
                    is_varlen=is_varlen,
                    cu=cu,
                    seed=SEED_BASE + group * 1000 + ordinal,
                    ordinal=ordinal,
                )
            )
    assert len(profiles) == 20
    return profiles


def _build_boundary(dtype: str, group: int = 0) -> list[dict]:
    """10 个 token 边界 × dense/varlen = 20 条/dtype。"""

    profiles = []
    for ordinal, (total_t, mode) in enumerate(
        (token, mode) for token in TOKEN_BOUNDARIES for mode in ("dense", "varlen")
    ):
        layout = LAYOUTS[ordinal % len(LAYOUTS)]
        chunk_size, v_dim = CHUNK_V_SLOTS[ordinal % len(CHUNK_V_SLOTS)]
        hk, hv = (1, 1) if total_t <= 1 else HEAD_PROFILES[ordinal % len(HEAD_PROFILES)]
        is_varlen = mode == "varlen"
        cu = None
        if is_varlen:
            _, cu = _varlen_plan(
                total_t,
                ("single" if total_t <= 1 else "short_front"),
                SEED_BASE + 100 + ordinal,
            )
        profiles.append(
            _base_spec(
                dtype,
                f"t{total_t}_{mode}_c{chunk_size}",
                layout=layout,
                scenario="varlen" if is_varlen else "dense",
                B=1 if is_varlen else 1,
                HK=hk,
                HV=hv,
                T=total_t,
                V=v_dim,
                chunk_size=chunk_size,
                is_varlen=is_varlen,
                cu=cu,
                seed=SEED_BASE + 100 + group * 1000 + ordinal,
                ordinal=ordinal,
            )
        )
    assert len(profiles) == 20
    return profiles


def _build_state(dtype: str, group: int = 0) -> list[dict]:
    """state_v_first × output_final_state × initial × intermediate = 16，
    再补 4 条 disable_recompute 组合，共 20 条/dtype。"""

    profiles = []
    ordinal = 0
    for state_v_first in (False, True):
        for output_final_state in (False, True):
            for has_initial in (False, True):
                for return_intermediate in (False, True):
                    scenario = (
                        "state_initial_final"
                        if has_initial and output_final_state
                        else "state_initial_only"
                        if has_initial
                        else "state_zero_final"
                        if output_final_state
                        else "dense"
                    )
                    spec = _base_spec(
                        dtype,
                        f"state_vf{int(state_v_first)}_of{int(output_final_state)}"
                        f"_ini{int(has_initial)}_ri{int(return_intermediate)}",
                        layout=LAYOUTS[ordinal % len(LAYOUTS)],
                        scenario=scenario,
                        B=1,
                        HK=2,
                        HV=4,
                        T=STATE_T_PAIRS[group % len(STATE_T_PAIRS)][ordinal % 2],
                        V=128,
                        chunk_size=64,
                        is_varlen=False,
                        cu=None,
                        seed=SEED_BASE + 200 + group * 1000 + ordinal,
                        ordinal=ordinal,
                    )
                    spec["state_v_first"] = state_v_first
                    spec["output_final_state"] = output_final_state
                    spec["return_intermediate_states"] = return_intermediate
                    profiles.append(spec)
                    ordinal += 1
    for disable_recompute in (False, True):
        for state_v_first in (False, True):
            spec = _base_spec(
                dtype,
                f"recompute{int(disable_recompute)}_vf{int(state_v_first)}",
                layout="TND" if state_v_first else "BNSD",
                # 线上失败用例的原始组合：state_initial_only 却要求 final。
                scenario="state_initial_only",
                B=1,
                HK=4,
                HV=8,
                T=3,
                V=128,
                chunk_size=64,
                is_varlen=True,
                cu=[0, 1, 2, 3],
                seed=SEED_BASE + 220 + ordinal,
                ordinal=ordinal,
            )
            # 与线上 state_initial_only 失败用例对齐：3 条单 token 序列，
            # 在固定 fused 计算语义下覆盖有初态衰减与 W@S 路径。
            spec.update(
                {
                    "state_v_first": state_v_first,
                    "output_final_state": True,
                    "disable_recompute": disable_recompute,
                    "return_intermediate_states": True,
                }
            )
            profiles.append(spec)
            ordinal += 1
    assert len(profiles) == 20
    return profiles


def _build_lengths(dtype: str, group: int = 0) -> list[dict]:
    """15 条链长用例：2 条结构特型 + 12 条正态采样链长 + 1 条极端链。

    固定计算语义在所有用例中一致；链长才是 final_state 漂移与流水线
    尾 drain 的真实压力维度。链长主体按正态分布采样（中心 T≈1024、
    std≈480，截断到 [64, 4096]），超长序列样例收敛为每组一条
    （g0=40K/g1=64K/g2=128K token，640/1024/2048 个 chunk），并用
    HK=HV=1、B=1 控制 CPU golden 的逐 token 递推耗时与设备显存。
    """

    EXTREME_T = (40960, 65536, 131072)
    GAUSS_CENTER = 1024
    GAUSS_STD = 480
    rng = random.Random(SEED_BASE + 700 + group * 1000)
    profiles = []

    def add(label, *, layout, scenario, B, HK, HV, T, is_varlen, cu, ordinal):
        spec = _base_spec(
            dtype,
            label,
            layout=layout,
            scenario=scenario,
            B=B,
            HK=HK,
            HV=HV,
            T=T,
            V=128,
            chunk_size=64,
            is_varlen=is_varlen,
            cu=cu,
            seed=SEED_BASE + 700 + group * 1000 + ordinal,
            ordinal=ordinal,
        )
        _validate_spec(spec)
        profiles.append(spec)

    # 结构特型：长链×高并行（B*Hv=64）与极短+极长序列同 pack。
    add("len_t1024_hv64", layout="BNSD", scenario="state_initial_final",
        B=2, HK=8, HV=32, T=1024, is_varlen=False, cu=None, ordinal=0)
    add("len_t2048_short_front", layout="TND", scenario="varlen",
        B=1, HK=1, HV=4, T=2048, is_varlen=True, cu=[0, 1, 2048], ordinal=1)

    # 正态采样链长：scenario/layout/head 轮转，varlen 用 balanced 切分。
    for ordinal in range(2, 14):
        total_t = int(round(rng.gauss(GAUSS_CENTER, GAUSS_STD)))
        while not 64 <= total_t <= 4096:
            total_t = int(round(rng.gauss(GAUSS_CENTER, GAUSS_STD)))
        scenario = ("state_zero_final", "dense", "state_initial_final",
                    "varlen")[ordinal % 4]
        hk, hv = HEAD_PROFILES[(ordinal * 5) % len(HEAD_PROFILES)]
        cu = None
        is_varlen = scenario == "varlen"
        if is_varlen:
            cu = _split_cu(total_t, min(4, total_t), SEED_BASE + 700 + ordinal)
        add(
            f"len_n{ordinal}_t{total_t}",
            layout=LAYOUTS[ordinal % len(LAYOUTS)],
            scenario=scenario,
            B=1 if is_varlen else 1 + ordinal % 2,
            HK=hk,
            HV=hv,
            T=total_t,
            is_varlen=is_varlen,
            cu=cu,
            ordinal=ordinal,
        )

    # 每组一条极端链：40K/64K/128K token 的单链漂移与 drain 极限。
    extreme_t = EXTREME_T[group % len(EXTREME_T)]
    add(
        f"len_t{extreme_t}_extreme",
        layout=LAYOUTS[group % len(LAYOUTS)],
        scenario=("state_initial_final", "state_zero_final", "dense")[group % 3],
        B=1,
        HK=1,
        HV=1,
        T=extreme_t,
        is_varlen=False,
        cu=None,
        ordinal=14,
    )
    assert len(profiles) == 15
    return profiles


def _build_heads(dtype: str, group: int = 0) -> list[dict]:
    """12 个 head 组合（含 GQA/GVA 比例与边界）= 10 条/dtype。"""

    profiles = []
    for ordinal, (hk, hv) in enumerate(HEAD_PROFILES[:10]):
        v_dim = 128
        chunk_size = 64
        scenario = SCENARIOS[ordinal % len(SCENARIOS)]
        if ordinal % 5 == 0 and scenario == "dense":
            scenario = "varlen"
        elif ordinal % 5 != 0 and scenario == "varlen":
            scenario = "dense"
        spec = _base_spec(
            dtype,
            f"head_hk{hk}_hv{hv}",
            layout=LAYOUTS[ordinal % len(LAYOUTS)],
            scenario=scenario,
            B=1 if ordinal % 5 == 0 else 1 + ordinal % 2,
            HK=hk,
            HV=hv,
            T=HEAD_T_SETS[group % len(HEAD_T_SETS)][ordinal % 4],
            V=v_dim,
            chunk_size=chunk_size,
            is_varlen=ordinal % 5 == 0,
            cu=[0, 1, 65, 129] if ordinal % 5 == 0 else None,
            seed=SEED_BASE + 400 + group * 1000 + ordinal,
            ordinal=ordinal,
        )
        if ordinal % 5 == 0:
            spec["T"] = 129
            spec["cu"] = [0, 1, 65, 129]
        profiles.append(spec)
    assert len(profiles) == 10
    return profiles


def _long_sequence_profiles(start: int) -> list[dict]:
    """补充 64K 和 128K 的双 V 头长链与变长尾块。"""
    profiles = []
    for tokens, layout, packed in (
        (65536, "BNSD", False),
        (65536, "TND", True),
        (131072, "BSND", False),
        (131072, "NTD", True),
    ):
        ordinal = start + len(profiles)
        # Include a single token, a partial chunk and a long trailing chain.
        cu = [0, 1, tokens // 4 + 2, tokens] if packed else None
        label = f"len_{tokens}_{layout.lower()}_{'packed' if packed else 'gva'}"
        spec = _base_spec(
            "bf16", label, layout=layout,
            scenario="varlen" if packed else "state_initial_final",
            B=1, HK=1, HV=1 if packed else 2, T=tokens, V=128,
            chunk_size=64, is_varlen=packed, cu=cu,
            seed=SEED_BASE + 800 + len(profiles), ordinal=ordinal,
        )
        spec["case_key"] = f"bf16_{label}"
        _validate_spec(spec)
        profiles.append(spec)
    return profiles


def _build_profiles() -> list[dict]:
    profiles = []
    for dtype in DTYPES:
        for group in range(PROFILE_GROUPS):
            group_profiles = (
                _build_core(dtype, group)
                + _build_boundary(dtype, group)
                + _build_state(dtype, group)
                + _build_lengths(dtype, group)
                + _build_heads(dtype, group)
            )
            assert len(group_profiles) == 85, (dtype, group, len(group_profiles))
            for profile in group_profiles:
                if group:
                    profile["label"] = f"g{group}_{profile['label']}"
                _validate_spec(profile)
                profile["case_key"] = f"{dtype}_{profile['label']}"
            profiles.extend(group_profiles)
    profiles.extend(_long_sequence_profiles(len(profiles)))
    # Hv/Hk > 16 excludes the prepare/H/O fallback.
    for norm, sigmoid in ((False, False), (False, True), (True, False), (True, True)):
        label = f"optional_norm{int(norm)}_sigmoid{int(sigmoid)}"
        spec = _base_spec(
            "bf16", label, layout="BNSD", scenario="state_initial_final",
            B=1, HK=1, HV=17, T=129, V=128, chunk_size=64, is_varlen=False,
            cu=None, seed=SEED_BASE + 900, ordinal=1,
        )
        spec.update(case_key=f"bf16_{label}", use_qk_l2norm_in_kernel=norm,
                    use_beta_sigmoid_in_kernel=sigmoid)
        _validate_spec(spec)
        profiles.append(spec)
    keys = [profile["case_key"] for profile in profiles]
    assert len(set(keys)) == len(keys), "case keys must be unique"
    _validate_coverage(profiles)
    return profiles


def _validate_coverage(profiles: list[dict]) -> None:
    if len(profiles) != 263:
        raise AssertionError(f"expected 263 profiles, got {len(profiles)}")
    if {profile["dtype"] for profile in profiles} != {"bf16"}:
        raise AssertionError("only bf16 is supported by the chunk64 kernel")
    for key, expected in (
        ("layout", set(LAYOUTS)),
        ("scenario", set(SCENARIOS)),
        ("chunk_size", {64}),
        ("V", {128}),
        ("is_varlen", {False, True}),
        ("state_v_first", {False, True}),
        ("output_final_state", {False, True}),
        ("use_exp2", {False}),
        ("use_qk_l2norm_in_kernel", {False, True}),
        ("use_beta_sigmoid_in_kernel", {False, True}),
        ("return_intermediate_states", {False, True}),
        ("disable_recompute", {False, True}),
    ):
        observed = {profile[key] for profile in profiles}
        if observed != expected:
            raise AssertionError(
                f"coverage for {key}: missing={sorted(expected - observed)}"
            )
    if {(profile["HK"], profile["HV"]) for profile in profiles} < set(HEAD_PROFILES):
        raise AssertionError("head coverage is incomplete")
    if not any(profile["is_varlen"] and profile["T"] <= 4 for profile in profiles):
        raise AssertionError("missing the one-token varlen case")


def _build_dc(accuracy: list[dict]) -> list[dict]:
    """从冻结矩阵选取边界、状态和 512 至 4096 的用例，再补足四种布局的 8K。"""
    indices = (
        *range(20, 40), 2, 4, 9, 13,
        85, 89, 93, 97, 101,
        3, 7, 11, 15, 19, 60,
        61, 88, 92, 96, 100, 104,
        173, 177, 181, 185, 189,
    )
    profiles = [accuracy[i] for i in indices]
    for layout, cu in (
        ("BNSD", None), ("BSND", None),
        ("NTD", [0, 65, 8192]), ("TND", [0, 1, 4096, 8192]),
    ):
        label = f"dc_8192_{layout.lower()}"
        spec = _base_spec(
            "bf16", label, layout=layout,
            scenario="varlen" if cu else "state_initial_final",
            B=1, HK=1, HV=2, T=8192, V=128, chunk_size=64,
            is_varlen=cu is not None, cu=cu,
            seed=SEED_BASE + 900 + len(profiles), ordinal=len(profiles),
        )
        spec["case_key"] = f"bf16_{label}"
        _validate_spec(spec)
        profiles.append(spec)
    assert len({p["case_key"] for p in profiles}) == 50
    assert max(p["T"] for p in profiles) == 8192
    return profiles


def _build_mss() -> list[dict]:
    profiles = []
    for ordinal, (chunk_size, v_dim) in enumerate(CHUNK_V_SLOTS):
        spec = _base_spec(
            "bf16",
            f"mss_c{chunk_size}_v{v_dim}",
            layout=LAYOUTS[ordinal % len(LAYOUTS)],
            scenario="state_initial_final",
            B=1,
            HK=2,
            HV=4,
            T=(129, 257, 257)[ordinal % 3],
            V=v_dim,
            chunk_size=chunk_size,
            is_varlen=ordinal % 2 == 1,
            cu=[0, 1, 65, 257] if ordinal % 2 == 1 else None,
            seed=SEED_BASE + 500 + ordinal,
            ordinal=ordinal,
        )
        spec["state_v_first"] = ordinal % 2 == 0
        spec["output_final_state"] = True
        spec["return_intermediate_states"] = True
        _validate_spec(spec)
        spec["case_key"] = f"mss_{ordinal}"
        profiles.append(spec)
    return profiles


def _build_perf() -> list[dict]:
    """20 条模型级代表用例，覆盖性能/显存任务的主要压力维度。

    - 长度梯度（5 条）：同一模型 head 配置（Hk=16,Hv=32）下 T 从 1K 到 16K，
      观察随链长的扩展趋势；
    - 模型锚点（2 条）：训练对齐 训练model.csv（B=2,Hk=Hv=32,T=8192 定长无
      状态输出），推理对齐 推理model.csv（B=1,Hk=16,Hv=32,T=11274 变长带
      最终状态）；
    - layout × 场景（4 条）：T=4096 下 BSND/NTD 定长、TND 变长与带状态组合；
    - head 比例（3 条）：GVA 1:4、GQA 1:8、GQA 1:4，观察 head 并行度影响；
    - varlen 形态（3 条）：T=8192 下 4 段均衡、短前哨、整条单序列；
    - 极端链（2 条）：T=32768 定长与 T=65536 单序列，Hk=Hv=1 控制显存，
      压流水线尾 drain 与长链漂移；
    - batch 梯度（1 条）：B=4 的大批量形态。
    性能/显存任务不接 CPU golden，长链不增加标杆耗时。
    """
    plans = (
        # label, layout, scenario, B, HK, HV, T, varlen_mode, output_final_state
        # 长度梯度：Hk=16,Hv=32 的模型 head 配置。
        ("perf_bnsd_dense_t1024", "BNSD", "dense", 2, 16, 32, 1024, None, False),
        ("perf_bnsd_dense_t2048", "BNSD", "dense", 2, 16, 32, 2048, None, False),
        ("perf_bnsd_dense_t4096", "BNSD", "dense", 2, 16, 32, 4096, None, False),
        ("perf_bnsd_dense_t8192", "BNSD", "dense", 2, 16, 32, 8192, None, False),
        ("perf_bnsd_dense_t16384", "BNSD", "dense", 2, 16, 32, 16384, None, False),
        # 模型锚点：训练（训练model.csv）与推理（推理model.csv）。
        ("perf_bnsd_train_t8192", "BNSD", "dense", 2, 32, 32, 8192, None, False),
        ("perf_tnd_infer_t11274", "TND", "varlen", 1, 16, 32, 11274, "balanced", True),
        # layout × 场景：T=4096 同形状下的布局与状态组合。
        ("perf_bsnd_dense_t4096", "BSND", "dense", 2, 16, 32, 4096, None, False),
        ("perf_ntd_dense_t4096", "NTD", "dense", 2, 16, 32, 4096, None, False),
        ("perf_tnd_varlen4_t4096", "TND", "varlen", 1, 16, 32, 4096, "balanced", True),
        ("perf_bnsd_state_t4096", "BNSD", "state_initial_final", 2, 16, 32, 4096, None, True),
        # head 比例：GVA 1:4、GQA 1:8、GQA 1:4。
        ("perf_bnsd_gva14_t4096", "BNSD", "dense", 2, 1, 4, 4096, None, False),
        ("perf_bnsd_gqa18_t4096", "BNSD", "dense", 1, 4, 32, 4096, None, False),
        ("perf_bnsd_gqa14_t4096", "BNSD", "dense", 2, 8, 32, 4096, None, False),
        # varlen 形态：T=8192 下均衡分段、短前哨与整条单序列。
        ("perf_tnd_varlen4_t8192", "TND", "varlen", 1, 16, 32, 8192, "balanced", True),
        ("perf_tnd_varlen_sf_t8192", "TND", "varlen", 1, 16, 32, 8192, "short_front", True),
        ("perf_tnd_varlen1_t8192", "TND", "varlen", 1, 16, 32, 8192, "single", True),
        # 极端链：Hk=Hv=1 控制显存，压长链 drain。
        ("perf_bnsd_dense_t32768", "BNSD", "dense", 1, 1, 1, 32768, None, False),
        ("perf_tnd_varlen1_t65536", "TND", "varlen", 1, 1, 1, 65536, "single", True),
        # batch 梯度：B=4 的大批量形态。
        ("perf_bsnd_dense_b4_t2048", "BSND", "dense", 4, 8, 32, 2048, None, False),
    )
    profiles = []
    for ordinal, (label, layout, scenario, B, HK, HV, T, varlen_mode, final) in enumerate(plans):
        cu = None
        if varlen_mode is not None:
            _, cu = _varlen_plan(T, varlen_mode, SEED_BASE + 600 + ordinal)
        spec = _base_spec(
            "bf16",
            label,
            layout=layout,
            scenario=scenario,
            B=B,
            HK=HK,
            HV=HV,
            T=T,
            V=128,
            chunk_size=64,
            is_varlen=varlen_mode is not None,
            cu=cu,
            seed=SEED_BASE + 600 + ordinal,
            ordinal=ordinal,
        )
        # Perf/memory tasks should exercise the full shape without making the
        # mathematical recurrence diverge. Signed random gates can keep
        # exp(g)>1 for long spans and grow even an FP64 state beyond FP32 range.
        # Keep the existing long-chain amplitude, but use non-positive decay
        # logits and non-negative delta coefficients; accuracy profiles retain
        # their original signed ranges.
        spec["g_range"] = [spec["g_range"][0], 0.0]
        spec["beta_range"] = [0.0, 1.0]
        spec["output_final_state"] = final
        spec["return_intermediate_states"] = False
        _validate_spec(spec)
        spec["case_key"] = f"perf_{ordinal}"
        profiles.append(spec)
    return profiles


def _input(name: str, dtype: str, value, *, input_type: str = "attr", shape=None) -> dict:
    return {
        "name": name,
        "type": input_type,
        "required": True,
        "dtype": dtype,
        "shape": shape,
        "range_values": value,
        "backward": False,
        "align_32B": None,
        "outlier_values": None,
    }


def _shapes(spec: dict) -> dict[str, list[int]]:
    return {
        "q": [spec["B"], spec["HK"], spec["T"], K_DIM],
        "k": [spec["B"], spec["HK"], spec["T"], K_DIM],
        "v": [spec["B"], spec["HV"], spec["T"], spec["V"]],
        "g": [spec["B"], spec["T"], spec["HV"]],
        "beta": [spec["B"], spec["T"], spec["HV"]],
    }


def _inputs(spec: dict, *, extended: bool) -> list[dict]:
    shapes = _shapes(spec)
    dtype = spec["dtype"]
    inputs = [
        _input("q", dtype, [-0.05, 0.05], input_type="tensor", shape=shapes["q"]),
        _input("k", dtype, [-0.05, 0.05], input_type="tensor", shape=shapes["k"]),
        _input("v", dtype, [-0.05, 0.05], input_type="tensor", shape=shapes["v"]),
        _input("g", "fp32", list(spec["g_range"]), input_type="tensor", shape=shapes["g"]),
        _input("beta", dtype, list(spec["beta_range"]), input_type="tensor", shape=shapes["beta"]),
        _input("scale", "float", SCALE),
        _input("chunk_size", "int", int(spec["chunk_size"])),
        _input("is_varlen", "bool", bool(spec["is_varlen"])),
        _input("scenario", "string", spec["scenario"]),
        _input("cu_seqlens_spec", "string", _cu_spec(spec["cu"])),
        _input("qkv_dtype", "string", dtype),
    ]
    if extended:
        inputs.extend(
            [
                _input("use_exp2", "bool", bool(spec["use_exp2"])),
                _input(
                    "use_qk_l2norm_in_kernel",
                    "bool",
                    bool(spec["use_qk_l2norm_in_kernel"]),
                ),
                _input(
                    "use_beta_sigmoid_in_kernel",
                    "bool",
                    bool(spec["use_beta_sigmoid_in_kernel"]),
                ),
                _input("allow_neg_eigval", "bool", bool(spec["allow_neg_eigval"])),
                _input("use_gate_in_kernel", "bool", bool(spec["use_gate_in_kernel"])),
                _input("disable_recompute", "bool", bool(spec["disable_recompute"])),
                _input(
                    "return_intermediate_states",
                    "bool",
                    bool(spec["return_intermediate_states"]),
                ),
                _input("state_v_first", "bool", bool(spec["state_v_first"])),
                _input("output_final_state", "bool", bool(spec["output_final_state"])),
                _input("layout", "string", spec["layout"]),
            ]
        )
    return inputs


def _case_payload(
    case_id: int,
    spec: dict,
    *,
    standard: dict,
    extended: bool,
    api_type: str = f"executor_{OP_NAME}",
) -> dict:
    return {
        "id": case_id,
        "default_seed": int(spec["seed"]),
        "name": f"{OP_NAME}_{case_id:04d}_{spec['case_key']}",
        "aclnn_name": ACLNN_NAME,
        "triton_name": None,
        "kernel_name": None,
        "version": "v2.1",
        "expected_error_msg": None,
        "api": "pytorch",
        "api_type": api_type,
        "aclnn_api_type": "aclnn_function",
        "triton_api_type": "triton_function",
        "fusion_api_type": "fusion_function",
        "fusion_mode": None,
        "dist_api_type": "dist_function",
        "kernel_api_type": "kernel_function",
        "backward": False,
        "standard": standard,
        "outputs": None,
        "inputs": _inputs(spec, extended=extended),
        "acl_json": "",
        "method_inputs": None,
        "tensor_input": None,
        "compute_times": None,
        "save_name": OP_NAME,
        "uuid": None,
        "downloaded": False,
        "is_boundary": bool(spec.get("label", "").startswith(("t", "state_", "mss_", "len_"))),
        "xrun_cs_name": None,
        "xrun_data": None,
        "strategy": None,
    }


def _emit(profiles, *, standard, out_path: Path, extended: bool, api_type: str) -> int:
    payloads = [
        _case_payload(
            case_id, spec, standard=standard, extended=extended, api_type=api_type
        )
        for case_id, spec in enumerate(profiles)
    ]
    out_path.write_text(
        json.dumps(payloads, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return len(payloads)


PROFILES = _build_profiles()


def _input_name(item) -> str:
    config = item[0] if isinstance(item, list) else item
    if isinstance(config, dict):
        return str(config["name"])
    return str(config.name)


def _configure_case(case_config, profile: dict, index: int):
    """把 ATK 按 yaml 采样的骨架 case 改写为冻结 profile。"""

    shapes = _shapes(profile)
    tensors = {
        "q": (profile["dtype"], shapes["q"], [-0.05, 0.05]),
        "k": (profile["dtype"], shapes["k"], [-0.05, 0.05]),
        "v": (profile["dtype"], shapes["v"], [-0.05, 0.05]),
        "g": ("fp32", shapes["g"], list(profile["g_range"])),
        "beta": (profile["dtype"], shapes["beta"], list(profile["beta_range"])),
    }
    attrs = {
        "scale": ("float", SCALE),
        "chunk_size": ("int", int(profile["chunk_size"])),
        "is_varlen": ("attr_bool", bool(profile["is_varlen"])),
        "scenario": ("string", profile["scenario"]),
        "cu_seqlens_spec": ("string", _cu_spec(profile["cu"])),
        "qkv_dtype": ("string", profile["dtype"]),
        "use_exp2": ("attr_bool", bool(profile["use_exp2"])),
        "use_qk_l2norm_in_kernel": (
            "attr_bool",
            bool(profile["use_qk_l2norm_in_kernel"]),
        ),
        "use_beta_sigmoid_in_kernel": (
            "attr_bool",
            bool(profile["use_beta_sigmoid_in_kernel"]),
        ),
        "allow_neg_eigval": ("attr_bool", bool(profile["allow_neg_eigval"])),
        "use_gate_in_kernel": ("attr_bool", bool(profile["use_gate_in_kernel"])),
        "disable_recompute": ("attr_bool", bool(profile["disable_recompute"])),
        "return_intermediate_states": (
            "attr_bool",
            bool(profile["return_intermediate_states"]),
        ),
        "state_v_first": ("attr_bool", bool(profile["state_v_first"])),
        "output_final_state": ("attr_bool", bool(profile["output_final_state"])),
        "layout": ("string", profile["layout"]),
    }

    for position, item in enumerate(case_config.inputs):
        name = _input_name(item)
        config = item[0] if isinstance(item, list) else item
        config.backward = False
        config.align_32B = None
        config.outlier_values = None
        if name in tensors:
            dtype, shape, values = tensors[name]
            config.dtype = dtype
            config.shape = list(shape)
            config.range_values = list(values)
            config.required = True
            continue
        if name in attrs:
            dtype, value = attrs[name]
            config.dtype = dtype
            config.shape = None
            config.range_values = value
            config.required = True
            continue
        raise ValueError(f"unhandled yaml input: {name}")

    case_config.id = index
    # ATK 会先用 -s 初始化 default_seed；尊重它，未设置时才回退到 profile 内的
    # 固定种子，这样 `GEN_CASES_SEED` 能改变生成出来的张量。
    case_config.default_seed = (
        int(case_config.default_seed)
        if case_config.default_seed is not None
        else int(profile["seed"])
    )
    case_config.name = f"{OP_NAME}_{index:04d}_{profile['case_key']}"
    case_config.aclnn_name = ACLNN_NAME
    case_config.api_type = f"executor_{OP_NAME}"
    case_config.backward = False
    case_config.expected_error_msg = None
    case_config.outputs = None
    case_config.save_name = OP_NAME
    case_config.is_boundary = bool(
        str(profile.get("label", "")).startswith(("t", "state_", "mss_", "len_"))
    )
    return case_config


if GENERATOR_REGISTRY is not None:

    # ATK 用静态解析读取注册名，这里必须是字面量而不是常量变量。
    # 26.9.24 的接口是 after_case_config：逐条改写 yaml 采样出的骨架。
    @GENERATOR_REGISTRY.register("generator_chunk_gated_delta_rule_fwd")
    class ChunkGatedDeltaRuleFwdGenerator(CaseGenerator):
        def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
            index = max(int(self.index) - 1, 0)
            profile = PROFILES[index % len(PROFILES)]
            return _configure_case(case_config, profile, index)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize the frozen chunk_gated_delta_rule_fwd ATK matrix."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可选：把精度套写到该路径；不传则只供 ATK 注册使用",
    )
    parser.add_argument("--dc", type=Path, help="生成 50 条确定性检测用例")
    parser.add_argument(
        "--mss",
        type=Path,
        default=None,
        help="可选：把 mss 套写到该路径",
    )
    parser.add_argument(
        "--perf",
        type=Path,
        default=None,
        help="可选：把 perf 套写到该路径",
    )
    parser.add_argument(
        "--inputs",
        choices=("extended", "legacy"),
        default="extended",
        help="extended=21 项（含 use_exp2/layout 等）；legacy=本仓 yaml 的 11 项",
    )
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    extended = args.inputs == "extended"
    accuracy = _build_profiles()
    mss = _build_mss()
    perf = _build_perf()

    n_acc = n_mss = n_perf = 0
    if args.output is not None:
        n_acc = _emit(
            accuracy,
            standard=STANDARD,
            out_path=args.output,
            extended=extended,
            api_type=f"executor_{OP_NAME}",
        )
    if args.dc is not None:
        _emit(
            _build_dc(accuracy), standard=MSS_STANDARD, out_path=args.dc,
            extended=extended, api_type=f"executor_{OP_NAME}",
        )
    if args.mss is not None:
        n_mss = _emit(
            mss,
            standard=MSS_STANDARD,
            out_path=args.mss,
            extended=extended,
            api_type=f"executor_{OP_NAME}",
        )
    if args.perf is not None:
        n_perf = _emit(
            perf,
            standard=PERF_STANDARD,
            out_path=args.perf,
            extended=extended,
            api_type=f"executor_{OP_NAME}",
        )
    if args.summary:
        from collections import Counter

        print(
            json.dumps(
                {
                    "accuracy": n_acc or len(accuracy),
                    "mss": n_mss or len(mss),
                    "perf": n_perf or len(perf),
                    "inputs": args.inputs,
                    "dtype": dict(sorted(Counter(p["dtype"] for p in accuracy).items())),
                    "layout": dict(sorted(Counter(p["layout"] for p in accuracy).items())),
                    "scenario": dict(
                        sorted(Counter(p["scenario"] for p in accuracy).items())
                    ),
                    "varlen": sum(1 for p in accuracy if p["is_varlen"]),
                    "state_v_first": sum(1 for p in accuracy if p["state_v_first"]),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
