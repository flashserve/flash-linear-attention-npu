"""``pre_process_bwd_kernel_merged`` 的 ATK 用例生成器（200 条双标杆 L1 精度矩阵）。

输入口径：**direct-input**（与 ``FLA_ATK/chunk_kda_fwd`` 一致）——每条用例直接在
``inputs`` 里声明算子的公开输入，不再用 marker tensor，也不把参数序列化成 ``case_spec``：

* ``q/k/w/d_o/dv``：真实张量，形状 ``[B,Hk,T,K]`` / ``[B,Hv,T,K]`` / ``[B,Hv,T,V]``，
  dtype 与值域都落在输入本身；
* ``g``（标量 gate，可选）、``gk``（逐 K gate，可选）：不传时 ``required=false`` 且
  ``range_values="null"``；
* ``scale`` / ``chunk_size``：标量属性；
* ``cu_seqlens``：按元素展开成 ``type="attrs"`` 的整型属性组（缺省时是单条 ``"null"``），
  executor 按 ATK 的聚合规则读成 ``list[int] | None``。

用例设计（shape / attr 的构造方式参考 ``ATK/skill/atk-quality-guard``）：维度取值用 2^n 与
2^n-1 的离散边界对、dtype 与 attr 按等价类全组合、并单独覆盖下/上边界档位。本算子的
``K = V = 128``、``chunk_size = 64``、``B = 1`` 是硬件约束，可遍历的轴是
**T / Hk / Hv / 变长窗口 / gate 模板 / 模型 dtype**。

矩阵规模 = 25 个 shape 档 × 4 种 gate 模板（无门控 / ``g``(模型 dtype) / ``g``(FP32) / ``gk``）
× 2 种模型 dtype（bf16 / fp16）= **200 条**；另有 4 条性能、5 条内存/确定性（覆盖 4 种模板组合 +
变长）、10 条反向拦截。

数值构造的约定（三条判据都靠它保证用例良态，详见 README）：

* ``q/k/w/d_o/dv`` 取 ``[-0.05, 0.05]`` 均匀分布，量级与模型侧 ``w_wy``/``dO`` 一致；
* gate 取 ``[-0.6, 0]``：单个 chunk 内的 ``2^{g_last-g}`` 落在 ``[0.66, 1.5]``（动态范围小），
  每个 chunk 的衰减 ``2^{g_last}`` 约 0.81（状态链收缩，长链不会发散）；
* ``scale = 1/sqrt(128)``。

引用的标准是 ``cv_fused_double_benchmark`` + 双标杆 L1（MARE <= 5.0 / MERE <= 1.5 /
RMSE <= 1.5）：``golden`` 是 CPU FP64 升精度真值，``benchmark`` 是 CPU 同精度契约标杆
（复刻算子的模型 dtype 链上舍入），``DUT`` 是 NPU 单算子。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig
except ModuleNotFoundError as exc:  # pragma: no cover - 无 ATK 时只走 main()
    if exc.name != "atk":
        raise
    CaseGenerator = None
    GENERATOR_REGISTRY = None
    CaseConfig = None


OP_NAME = "pre_process_bwd_kernel_merged"
ACLNN_NAME = "PreProcessBwdKernelMerged"
HERE = Path(__file__).resolve().parent
K_DIM = 128
V_DIM = 128
CHUNK_SIZE = 64
SCALE = 0.08838834764831845           # 1 / sqrt(128)
QK_RANGE = [-0.05, 0.05]
DV_RANGE = [-0.05, 0.05]
GATE_RANGE = [-0.6, 0.0]
SEED_BASE = 20261014

STANDARD = {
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

# 25 个 shape 档：(名称, T, Hk, Hv, cu_seqlens 或 None, 档位说明)。
# 变长档里 cu_seqlens 描述 packed 输入，本算子一次 launch 只处理 [cu[0], cu[1]) 这一段窗口。
SHAPES = [
    ("t1_h1", 1, 1, 1, None, "下边界：单 token / 单 head"),
    ("t63_h1", 63, 1, 1, None, "2^n-1：不足 1 chunk"),
    ("t64_h1", 64, 1, 1, None, "恰好 1 chunk"),
    ("t65_h1_hv2", 65, 1, 2, None, "1 chunk + 尾块；GVA 2:1"),
    ("t127_h1_hv2", 127, 1, 2, None, "2^n-1：2 chunk 内的尾块"),
    ("t128_h2", 128, 2, 2, None, "2 chunk"),
    ("t129_h2_hv4", 129, 2, 4, None, "2^n+1：尾块；GVA 2:1"),
    ("t512_h2_hv4_varlen_window", 512, 2, 4, [0, 192, 512], "变长：packed T=512，本 launch 处理 [0,192)"),
    ("t255_h4", 255, 4, 4, None, "2^n-1：4 chunk 内的尾块"),
    ("t256_h4", 256, 4, 4, None, "4 chunk"),
    ("t257_h4_hv8", 257, 4, 8, None, "2^n+1：尾块；GVA 2:1"),
    ("t511_h4_hv8", 511, 4, 8, None, "2^n-1：8 chunk 内的尾块；GVA 2:1"),
    ("t512_h8", 512, 8, 8, None, "8 chunk"),
    ("t513_h8_varlen_mid_window", 513, 8, 8, [64, 320, 513], "变长：中间段 [64,320)（bos > 0）"),
    ("t1023_h8_hv16", 1023, 8, 16, None, "2^n-1：16 chunk 内的尾块；GVA 2:1"),
    ("t1024_h16", 1024, 16, 16, None, "16 chunk"),
    ("t1025_h16", 1025, 16, 16, None, "2^n+1：尾块"),
    ("t2047_h16_hv32_varlen", 2047, 16, 32, [0, 512, 2047], "变长 [0,512)；GVA 2:1"),
    ("t2048_h32", 2048, 32, 32, None, "32 chunk；模型规模 head 数"),
    ("t4095_h32", 4095, 32, 32, None, "2^n-1：64 chunk 内的尾块"),
    ("t4096_h32", 4096, 32, 32, None, "64 chunk"),
    ("t8191_h8", 8191, 8, 8, None, "2^n-1：128 chunk 内的尾块（长链）"),
    ("t8192_h4_varlen_tail_window", 8192, 4, 4, [1024, 4096, 8192], "变长：末段 [1024,4096)，48 chunk"),
    ("t16383_h4", 16383, 4, 4, None, "上边界：256 chunk（长链尾块）"),
    ("t256_h96", 256, 96, 96, None, "Hv = 96 > 核数：每核串多个 head"),
]

# gate 模板 x 模型 dtype：4 x 2 = 8 个模板实例（对应算子 4 组 gate 模板参数）。
GATE_TEMPLATES = (("none", "none"), ("g", "model"), ("g", "fp32"), ("gk", "model"))
DTYPES = ["bf16", "fp16"]

PERF_KEYS = ("bf16_g_fp32_t512_h2_hv4_varlen_window", "bf16_g_fp32_t256_h4",
             "bf16_g_fp32_t4096_h32", "bf16_g_fp32_t256_h96")
MSS_KEYS = ("bf16_none_none_t256_h4", "bf16_g_model_t256_h4", "bf16_g_fp32_t256_h4",
            "bf16_gk_model_t256_h4", "bf16_gk_model_t2047_h16_hv32_varlen")

# 反向（拦截）用例的期望报错：host tiling 只给出 aclnnStatus，具体规则见用例名与 note。
NEGATIVE_EXPECT = "aclnnStatus=161001"


def _tensor(name: str, dtype: str, shape, range_values) -> dict:
    """真实张量输入；``range_values="null"`` 表示该可选输入本用例不传。"""
    return {
        "name": name, "type": "tensor", "required": range_values != "null", "dtype": dtype,
        "shape": None if shape is None else [int(x) for x in shape], "range_values": range_values,
        "backward": False, "align_32B": None, "outlier_values": None,
    }


def _attr(name: str, dtype: str, value) -> dict:
    return {
        "name": name, "type": "attr", "required": True, "dtype": dtype, "shape": None,
        "range_values": value, "backward": False, "align_32B": None, "outlier_values": None,
    }


def _attrs_group(name: str, values) -> list[dict]:
    """变长元数据：按元素展开成 ``type="attrs"`` 的整型属性组；缺省时是单条 ``"null"``。"""
    if values is None:
        return [{
            "name": name, "type": "attrs", "required": False, "dtype": "string", "shape": None,
            "range_values": "null", "backward": False, "align_32B": None, "outlier_values": None,
        }]
    return [{
        "name": name, "type": "attrs", "required": False, "dtype": "int", "shape": None,
        "range_values": int(value), "backward": False, "align_32B": None, "outlier_values": None,
    } for value in values]


def _case_name(dtype: str, gate: str, gate_dtype: str, shape_name: str) -> str:
    return f"{dtype}_{gate}_{gate_dtype}_{shape_name}"


def _spec(dtype: str, gate: str, gate_dtype: str, shape) -> dict:
    shape_name, t, hk, hv, cu, note = shape
    window = (cu[1] - cu[0]) if cu else t
    return dict(
        name=_case_name(dtype, gate, gate_dtype, shape_name),
        dtype=dtype, gate=gate, g_dtype=gate_dtype, g_head="Hv",
        B=1, Hk=hk, Hv=hv, T=t, cu=list(cu) if cu else None,
        chunk_size=CHUNK_SIZE, scale=SCALE,
        nt=(window + CHUNK_SIZE - 1) // CHUNK_SIZE,
        size_class=("small" if t <= 256 else "medium" if t <= 4096 else "large"),
        note=note,
    )


def build_accuracy_specs() -> list[dict]:
    """200 条精度用例：25 个 shape 档 x 4 种 gate 模板 x 2 种模型 dtype。"""
    out = []
    for dtype in DTYPES:
        for gate, gate_dtype in GATE_TEMPLATES:
            for shape in SHAPES:
                out.append(_spec(dtype, gate, gate_dtype, shape))
    assert len(out) == 200, len(out)
    return out


def _select(keys) -> list[dict]:
    wanted = set(keys)
    specs = [spec for spec in build_accuracy_specs() if spec["name"] in wanted]
    missing = wanted - {spec["name"] for spec in specs}
    if missing:
        raise ValueError(f"unknown case keys: {sorted(missing)}")
    return specs


def build_perf_specs() -> list[dict]:
    return _select(PERF_KEYS)


def build_mss_specs() -> list[dict]:
    return _select(MSS_KEYS)


def _case_payload(case_id: int, spec: dict) -> dict:
    """把一条 spec 展开成 direct-input 用例：公开输入 + 属性，不带 marker / case_spec。"""
    dtype = str(spec["dtype"])
    batch, total_t = int(spec["B"]), int(spec["T"])
    key_heads, value_heads = int(spec["Hk"]), int(spec["Hv"])
    gate = str(spec["gate"])
    gate_heads = key_heads if str(spec.get("g_head", "Hv")) == "Hk" else value_heads
    inputs = [
        _tensor("q", dtype, (batch, key_heads, total_t, K_DIM), QK_RANGE),
        _tensor("k", dtype, (batch, key_heads, total_t, K_DIM), QK_RANGE),
        _tensor("w", dtype, (batch, value_heads, total_t, K_DIM), QK_RANGE),
        _tensor("d_o", dtype, (batch, value_heads, total_t, V_DIM), DV_RANGE),
        _tensor("dv", dtype, (batch, value_heads, total_t, V_DIM), DV_RANGE),
    ]
    if gate in ("g", "both"):
        gate_dtype = "fp32" if str(spec.get("g_dtype")) == "fp32" else str(spec.get("g_native", dtype))
        inputs.append(_tensor("g", gate_dtype, (batch, gate_heads, total_t), GATE_RANGE))
    else:
        inputs.append(_tensor("g", dtype, (batch, value_heads, total_t), "null"))
    if gate in ("gk", "both"):
        inputs.append(_tensor("gk", str(spec.get("gk_dtype", "model")).replace("model", dtype),
                              (batch, value_heads, total_t, K_DIM), GATE_RANGE))
    else:
        inputs.append(_tensor("gk", dtype, (batch, value_heads, total_t, K_DIM), "null"))
    inputs.append(_attr("scale", "float", float(spec["scale"])))
    inputs.append(_attr("chunk_size", "int", int(spec.get("chunk_size", CHUNK_SIZE))))
    inputs.append(_attrs_group("cu_seqlens", spec.get("cu")))
    return {
        "id": case_id,
        "default_seed": SEED_BASE + case_id,
        "name": f"{OP_NAME}_{case_id:04d}_{spec['name']}",
        "aclnn_name": ACLNN_NAME,
        "version": "v2.1",
        "api": "pytorch",
        "api_type": f"executor_{OP_NAME}",
        "backward": False,
        "standard": STANDARD,
        "expected_error_msg": str(spec.get("expected_error_msg") or ""),
        "outputs": None,
        "inputs": inputs,
        "save_name": OP_NAME,
    }


def _payloads(specs: list[dict], start: int = 0) -> list[dict]:
    return [_case_payload(start + index, spec) for index, spec in enumerate(specs)]


def _find_input(payload: dict, name: str):
    for item in payload["inputs"]:
        if isinstance(item, list):
            if item and item[0]["name"] == name:
                return item
        elif item["name"] == name:
            return item
    raise KeyError(f"input {name!r} not found in payload")


def _set_shape_dim(payload: dict, name: str, dim: int, value: int) -> None:
    item = _find_input(payload, name)
    item["shape"][dim] = int(value)


# 反向（拦截）用例：从正向用例派生——只改触发拦截的那一处输入，其余保持可执行的合法形态。
NEGATIVE_SPECS = (
    dict(case_key="neg_01_g_and_gk_both", base="bf16_g_model_t256_h4", kind="add_gk",
         note="g 与 gk 同时非空：互斥，必须拦截"),
    dict(case_key="neg_02_k_not_128", base="bf16_none_none_t256_h4", kind="k512",
         note="K=512：本版只支持 K = V = 128"),
    dict(case_key="neg_03_v_not_128", base="bf16_none_none_t256_h4", kind="v96",
         note="V=96：本版只支持 K = V = 128"),
    dict(case_key="neg_04_hv_not_multiple_of_hk", base="bf16_none_none_t256_h4", kind="hk3",
         note="Hk=3 Hv=4：GVA 映射不成立"),
    dict(case_key="neg_05_dense_b_gt_one", base="bf16_none_none_t256_h4", kind="b2",
         note="未传 cu_seqlens 且 B=2：一次 launch 只处理一个 segment"),
    dict(case_key="neg_06_chunk_size_not_64", base="bf16_none_none_t256_h4", kind="cs128",
         note="chunk_size=128 与本版 tiling 不匹配"),
    dict(case_key="neg_07_g_shape_mismatch", base="bf16_g_model_t65_h1_hv2", kind="g_head_hk",
         note="g 为 [B,Hk,T] 而非 [B,Hv,T]"),
    dict(case_key="neg_08_gk_dtype_fp32", base="bf16_gk_model_t256_h4", kind="gk_fp32",
         note="gk 为 FP32：逐 K gate 必须与 q/k 同 dtype"),
    dict(case_key="neg_09_cu_seqlens_too_short", base="bf16_none_none_t256_h4", kind="cu_short",
         note="cu_seqlens 只有 1 个元素，无法给出 [bos, eos)"),
    dict(case_key="neg_10_empty_tensor", base="bf16_none_none_t256_h4", kind="t0",
         note="T=0：空 tensor 必须给出明确错误"),
)


def _apply_negative(payload: dict, kind: str) -> None:
    if kind == "add_gk":
        item = _find_input(payload, "gk")
        item["range_values"] = GATE_RANGE
        item["required"] = True
    elif kind == "k512":
        for name in ("q", "k", "w"):
            _set_shape_dim(payload, name, 3, 512)
    elif kind == "v96":
        for name in ("d_o", "dv"):
            _set_shape_dim(payload, name, 3, 96)
    elif kind == "hk3":
        for name in ("q", "k"):
            _set_shape_dim(payload, name, 1, 3)
    elif kind == "b2":
        for name in ("q", "k", "w", "d_o", "dv", "g", "gk"):
            _set_shape_dim(payload, name, 0, 2)
    elif kind == "cs128":
        _find_input(payload, "chunk_size")["range_values"] = 128
    elif kind == "g_head_hk":
        _set_shape_dim(payload, "g", 1, 1)
    elif kind == "gk_fp32":
        _find_input(payload, "gk")["dtype"] = "fp32"
    elif kind == "cu_short":
        group = _find_input(payload, "cu_seqlens")
        group[:] = _attrs_group("cu_seqlens", [0])[:1]
    elif kind == "t0":
        for name in ("q", "k", "w", "d_o", "dv", "g", "gk"):
            _set_shape_dim(payload, name, 2, 0)
    else:  # pragma: no cover - 生成器内部错误
        raise ValueError(f"unknown negative mutation: {kind}")


def build_negative_payloads() -> list[dict]:
    base_by_name = {spec["name"]: spec for spec in build_accuracy_specs()}
    out = []
    for index, negative in enumerate(NEGATIVE_SPECS):
        case_id = len(build_accuracy_specs()) + index
        payload = _case_payload(case_id, base_by_name[negative["base"]])
        _apply_negative(payload, negative["kind"])
        payload["name"] = f"{OP_NAME}_{case_id:04d}_{negative['case_key']}"
        payload["expected_error_msg"] = NEGATIVE_EXPECT
        out.append(payload)
    return out


if GENERATOR_REGISTRY is not None:  # pragma: no cover - 需要安装 ATK

    @GENERATOR_REGISTRY.register(f"generator_{OP_NAME}")
    class Generator(CaseGenerator):
        """供 `atk case -f <op>.yaml -p gen_<op>.py -dt N` 使用：按索引冻结每条用例。"""

        def __init__(self, config):
            super().__init__(config)
            if CaseConfig is None:
                raise RuntimeError("ATK is required to build CaseConfig objects")
            self.cases = [CaseConfig(**payload) for payload in _payloads(build_accuracy_specs())]
            self.length = len(self.cases)
            self.index = 0

        def generate(self) -> CaseConfig:
            case = self.cases[self.index]
            self.index += 1
            return case


def _write(path: Path, payloads: list[dict]) -> None:
    path.write_text(json.dumps(payloads, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_matrices(output_dir: Path) -> dict:
    """落地四份用例矩阵；``_perf`` / ``_mss`` 保留正向矩阵里的原 id（子集口径）。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy = _payloads(build_accuracy_specs())

    def subset(specs):
        picked = []
        for spec in specs:
            suffix = f"_{spec['name']}"
            match = [payload for payload in accuracy if payload["name"].endswith(suffix)]
            if len(match) != 1:
                raise KeyError(f"subset case not found: {spec['name']}")
            picked.append(copy.deepcopy(match[0]))
        return picked

    perf = subset(build_perf_specs())
    mss = subset(build_mss_specs())
    negative = build_negative_payloads()
    _write(output_dir / f"atk_{OP_NAME}.json", accuracy)
    _write(output_dir / f"atk_{OP_NAME}_perf.json", perf)
    _write(output_dir / f"atk_{OP_NAME}_mss.json", mss)
    _write(output_dir / f"atk_{OP_NAME}_negative.json", negative)
    return {"accuracy": len(accuracy), "perf": len(perf), "mss": len(mss), "negative": len(negative)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--smoke-arch", choices=("arch22", "arch35"))
    parser.add_argument("--output", type=Path, help="Destination of the generated smoke manifest")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if bool(args.smoke_arch) != bool(args.output):
        parser.error("--smoke-arch and --output must be used together")
    if args.smoke_arch:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from smoke_manifest import make_group, write_manifest

        platform = {"arch22": "A2", "arch35": "A5"}[args.smoke_arch]
        rows = _payloads(build_accuracy_specs())
        group = make_group(f"{OP_NAME}-{platform}-upstream", f"executor_{OP_NAME}.py", "native", rows)
        write_manifest(args.output, [group])
        if args.summary:
            print(f"{args.smoke_arch}: {len(rows)} smoke cases")
        return
    counts = write_matrices(args.output_dir)
    if args.summary:
        combos = {}
        for spec in build_accuracy_specs():
            key = f"{spec['dtype']}/{spec['gate']}/{spec['g_dtype']}"
            combos[key] = combos.get(key, 0) + 1
        print("accuracy={accuracy} perf={perf} mss={mss} negative={negative}".format(**counts))
        print("combos=" + json.dumps(combos, ensure_ascii=False))
        print("nt_span=" + json.dumps(sorted({spec["nt"] for spec in build_accuracy_specs()})))


if __name__ == "__main__":
    main()
