"""Preserve SOW cases and rebuild their C=64 metadata; does not generate ATK cases."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[4]
CASE_DIR = Path(__file__).resolve().parents[1]
SOURCE_NAME = "FlashLinearAttention众智任务工作范围说明书-GDN2(2) (2).docx"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CHUNK_SIZE = 64


def kda_configuration():
    api_path = ROOT / "torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py"
    perf_path = ROOT / "tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd_perf.json"
    executor_path = ROOT / "tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py"
    api = next(node for node in ast.parse(api_path.read_text()).body
               if isinstance(node, ast.FunctionDef) and node.name == "npu_chunk_kda_fwd")
    compatible = {"layout", "initial_state", "output_final_state", "safe_gate", "lower_bound",
                  "use_gate_in_kernel", "A_log", "dt_bias", "disable_recompute",
                  "return_intermediate_states", "state_v_first", "epsilon",
                  "use_qk_l2norm_in_kernel", "use_exp2"}
    defaults = {arg.arg: ast.literal_eval(value)
                for arg, value in zip(api.args.kwonlyargs, api.args.kw_defaults)
                if arg.arg in compatible}
    if set(defaults) != compatible:
        raise ValueError("KDA default signature changed; review the GDN2 configuration")
    rows = json.loads(perf_path.read_text())
    if len(rows) != 1:
        raise ValueError("Expected one current KDA performance profile; review before choosing")
    row = rows[0]
    spec = json.loads(next(item["range_values"] for item in row["inputs"]
                           if item["name"] == "case_spec"))
    executor = next(node for node in ast.parse(executor_path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "_public_kwargs")
    forwarded = {key.value for node in ast.walk(executor) if isinstance(node, ast.Dict)
                 for key in node.keys if isinstance(key, ast.Constant)}
    if "use_qk_l2norm_in_kernel" in forwarded:
        raise ValueError("KDA executor now forwards L2Norm; review its effective default")
    profile_keys = ("layout", "output_final_state", "safe_gate", "lower_bound",
                    "use_gate_in_kernel", "disable_recompute", "return_intermediate_states",
                    "state_v_first", "epsilon", "use_qk_l2norm_in_kernel", "use_exp2")
    profile = {key: spec.get(key, defaults[key]) for key in profile_keys}
    profile["use_qk_l2norm_in_kernel"] = defaults["use_qk_l2norm_in_kernel"]
    return {
        "basis": "user_confirmed_follow_current_repository_KDA",
        "api_defaults": defaults,
        "effective_lower_bound_when_unspecified": -5.0,
        "performance_profile": {
            "source_case_id": row["id"], "source_case_key": spec["case_key"],
            "call_options": profile,
            "input_options": {"initial_state_present": bool(spec["initial_state"]),
                              "g_dtype": {"fp32": "float32", "bf16": "bfloat16"}[spec["g_dtype"]],
                              "A_log_present": bool(spec["use_gate_in_kernel"]),
                              "dt_bias_present": bool(spec["dt_bias"])},
            "scale_rule": "K**-0.5",
            "note": "KDA executor omits Q/K L2Norm; its effective value is the public default False. "
                    "Use each GDN2 case's own shape and variable-length metadata."},
        "adaptations": ["KDA scalar beta activation and beta_eff are not GDN2 b/w_gate semantics",
                        "GDN2 initial_state alias/mutation follows the confirmed GDN2 contract, not KDA side effects",
                        "L2Norm-enabled and state/output variations remain functional coverage requirements"],
        "sources": [{"file": str(path.relative_to(ROOT)),
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path in (api_path, perf_path, executor_path)]}


def repository_test_evidence():
    evidence = []
    for op in ("chunk_kda_fwd", "chunk_gated_delta_rule_fwd"):
        for suffix in ("", "_perf"):
            path = ROOT / "tests" / "atk" / op / f"atk_{op}{suffix}.json"
            rows = json.loads(path.read_text())
            families = {}
            for row in rows:
                fields = {item["name"]: item for item in row["inputs"]}
                if "case_spec" in fields:
                    spec = json.loads(fields["case_spec"]["range_values"])
                    family = (spec["K"], spec["V"], spec.get("q_dtype", spec.get("dtype")),
                              spec["chunk_size"])
                else:
                    family = (fields["q"]["shape"][-1], fields["v"]["shape"][-1],
                              fields["q"]["dtype"], fields["chunk_size"]["range_values"])
                families[family] = families.get(family, 0) + 1
            evidence.append({"file": str(path.relative_to(ROOT)),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "case_count": len(rows), "kind": "test_definitions_not_execution_results",
                             "families": [{"K": k, "V": v, "dtype": dtype,
                                           "chunk_size": c, "count": count}
                                          for (k, v, dtype, c), count in sorted(families.items())]})
    return evidence


def case_table(source, manifest):
    lines = ["# GDN2 前向验收场景表（C=64）", "",
             "目标：A2/A3/A5，一个大融合前向，正常路径单次 kernel launch。六阶段仅为数学划分。", "",
             "本表与 JSON 一起留存；后续测试读取 `model_cases.json`，原始字段见 `model_cases.source.json`。",
             "K/V、dtype 按用户要求参考仓内 GDN/KDA 测试定义补充；它们不是原 DOCX 明示字段，也不是 GDN2 设备验收结果。", "",
             f"- K={manifest['tensor_spec']['K']}，V={manifest['tensor_spec']['V']}。",
             f"- 功能精度 dtype：{manifest['tensor_spec']['dtypes']}；性能主 dtype：{manifest['tensor_spec']['performance_dtypes']}。",
             "- 用户确认配置与当前 KDA 一致：公开默认值与显式性能配置分别存入 JSON，见下表。",
             "- 当前为场景及配置源；DUT/标杆、输入值域和正式 ATK 接入仍待完成。",
             "- chunk 最大值是单序列值；chunk 总数是本 case 全部逻辑序列之和。尾长为末 chunk 的有效 token 数。", "",
             "| 原始 ID | 模式 | 原文 B | 规范化序列数 | 长度说明 | 总 token | H | chunk 最大值 | chunk 总数 | 尾长范围 | 修正/说明 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for raw, case in zip(source["cases"], manifest["cases"]):
        cid = raw["source_case_id"]
        if case["normalization_status"] != "confirmed":
            lines.append(f"| {cid} | varlen | {raw['batch_size']} | 待确认 | 原始列表已保留 | — | {raw['head_num']} | — | — | — | 列表解释待确认 |")
            continue
        lengths = case["lengths"]
        if cid <= 20:
            description = f"每序列 {case['sequence_length']}"
        elif cid <= 24:
            description = f"{lengths[0]},{lengths[1]},…,{lengths[-1]}"
        elif cid == 25:
            description = ",".join(map(str, lengths))
        else:
            description = f"cu_seqlens，0→{case['cu_seqlens'][-1]}；长度 {min(lengths)}–{max(lengths)}"
        tails = case["last_chunk_valid_tokens"]
        tail = str(min(tails)) if min(tails) == max(tails) else f"{min(tails)}–{max(tails)}"
        note = "；".join(f"{change['field']}: {change['original']}→{change.get('normalized', change.get('normalized_max_per_sequence'))}"
                        for change in case["changes"]) or "按 C=64 计算"
        if cid == 25:
            note += "；用户确认按实际 5 条长度修正，原文 B=6 保留"
        elif cid in (26, 27):
            note += f"；用户确认原列表作为偏移；{len(case['cu_seqlens'])} 项偏移对应 {len(lengths)} 条序列"
        lines.append(f"| {cid} | {case['mode']} | {raw['batch_size']} | {case['sequence_count']} | {description} | {case['total_tokens']} | {case['head_num']} | {case['num_chunks_max_per_sequence']} | {case['num_chunks_total']} | {tail} | {note} |")
    lines += ["", "## 仓内 K/V 与 dtype 依据", "",
              "| 测试定义 | 数量 | K/V、dtype、chunk 组合 |", "| --- | --- | --- |"]
    for item in manifest["repository_test_evidence"]:
        families = "; ".join(f"{f['K']}/{f['V']}/{f['dtype']}/C{f['chunk_size']} ({f['count']})"
                             for f in item["families"])
        lines.append(f"| {item['file']} | {item['case_count']} | {families} |")
    lines += ["", "共同性能配置为 K=V=128、BF16、C=64；GDN 精度矩阵同时覆盖 FP16。",
              "本轮采用共同配置作为性能主规格，并保留 BF16/FP16 功能精度覆盖。",
              "GDN 额外的 V=256、C=128 或 KDA 的其他支持声明，不自动扩展为本次 GDN2 验收规格。", "",
              "## KDA 默认值与性能主配置", "",
              "| 配置 | KDA 公开默认值（沿用） | KDA 当前性能用例有效值（性能主配置） |",
              "| --- | --- | --- |"]
    config = manifest["kda_configuration"]
    for key, value in config["performance_profile"]["call_options"].items():
        lines.append(f"| {key} | `{config['api_defaults'][key]}` | `{value}` |")
    lines += ["", "性能输入：FP32 raw g，提供 A_log/dt_bias，无初始状态；scale=K**-0.5。",
              "原 KDA 性能用例未传 Q/K L2Norm 参数，executor 也未转发，因此实际为公开默认 False。",
              "保留 L2Norm 开启等功能覆盖，不能把性能主配置关闭某开关理解为不实现该阶段。",
              "b/w_gate 仍是 GDN2 独立通道门控，不继承 KDA beta 激活或输入原地更新语义。", "",
              "## 已确认的性能目标", "",
              "速度比 = H200 完整前向耗时 / NPU 完整融合前向耗时。",
              "A2/A3 速度比 ≥0.5，即 NPU 耗时 ≤2×H200；A5 速度比 ≥1.0，即 NPU 耗时 ≤H200。",
              "所有 27 个 case 继承上述性能配置和各自平台目标；未有实测基线或达标结果。", ""]
    return "\n".join(lines)


def text(element):
    return "".join(node.text or "" for node in element.iter(W + "t"))


def read_source(path):
    with ZipFile(path) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
    for table in document.iter(W + "tbl"):
        rows = table.findall(W + "tr")
        if not rows:
            continue
        header = [text(cell) for cell in rows[0].findall(W + "tc")]
        if header != ["用例ID", "batch_size", "sequence_length", "head_num", "num_chunk"]:
            continue
        cases = []
        for row in rows[1:]:
            cells = [text(cell) for cell in row.findall(W + "tc")]
            cases.append({"source_case_id": int(cells[0]), "batch_size": int(cells[1]),
                          "sequence_length": cells[2], "head_num": int(cells[3]),
                          "num_chunk": int(cells[4])})
        if [case["source_case_id"] for case in cases] != list(range(1, 28)):
            raise ValueError("Expected exactly the 27 original case IDs in order")
        return {"source_file": path.name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_table": "附件/验收场景汇总", "cases": cases}
    raise ValueError("Cannot locate the acceptance case table")


def listed_values(value):
    match = re.search(r"\[([^]]+)\]", value)
    if not match:
        raise ValueError(f"Missing variable-length list: {value}")
    items = [int(item) for item in re.findall(r"\d+", match[1])]
    if "…" in match[1] or "..." in match[1]:
        if len(items) != 3:
            raise ValueError("Expected first, second, last in an arithmetic sequence")
        first, second, last = items
        step = second - first
        if step <= 0 or (last - first) % step:
            raise ValueError("Invalid arithmetic sequence")
        return list(range(first, last + 1, step))
    return items


def normalize(source, resolve_counts):
    result = []
    for raw in source["cases"]:
        cid = raw["source_case_id"]
        case = {"id": f"sow_{cid:02d}", "source_case_id": cid,
                "mode": "dense" if cid <= 20 else "varlen",
                "head_num": raw["head_num"], "chunk_size": CHUNK_SIZE,
                "normalization_status": "confirmed", "changes": []}
        if cid <= 20:
            lengths = [int(raw["sequence_length"])] * raw["batch_size"]
            case["sequence_length"] = int(raw["sequence_length"])
        else:
            values = listed_values(raw["sequence_length"])
            if cid >= 25 and not resolve_counts:
                case.update(normalization_status="pending_sequence_interpretation", lengths=None,
                            sequence_count=None, physical_batch_size=1,
                            proposed_interpretation="lengths" if cid == 25 else "cu_seqlens")
                result.append(case)
                continue
            if cid in (26, 27):
                if values[0] != 0 or any(b <= a for a, b in zip(values, values[1:])):
                    raise ValueError(f"Invalid cu_seqlens in case {cid}")
                lengths = [b - a for a, b in zip(values, values[1:])]
            else:
                lengths = values
            if cid <= 24 and len(lengths) != raw["batch_size"]:
                raise ValueError(f"Wrong sequence count in case {cid}")
            if cid >= 25:
                case["changes"].append({"field": "sequence_count", "original": raw["batch_size"],
                                        "normalized": len(lengths),
                                        "reason": "User-confirmed actual list interpretation"})
        if not lengths or any(length <= 0 for length in lengths):
            raise ValueError(f"Non-positive or missing sequence length in case {cid}")
        chunks = [(length + CHUNK_SIZE - 1) // CHUNK_SIZE for length in lengths]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        case.update(sequence_count=len(lengths),
                    physical_batch_size=len(lengths) if cid <= 20 else 1,
                    lengths=lengths, cu_seqlens=offsets if cid > 20 else None,
                    total_tokens=sum(lengths), num_chunks_per_sequence=chunks,
                    num_chunks_total=sum(chunks), num_chunks_max_per_sequence=max(chunks),
                    last_chunk_valid_tokens=[(length - 1) % CHUNK_SIZE + 1 for length in lengths])
        if raw["num_chunk"] != max(chunks):
            case["changes"].append({"field": "num_chunk", "original": raw["num_chunk"],
                                    "normalized_max_per_sequence": max(chunks),
                                    "reason": "Recomputed from actual lengths with C=64"})
        result.append(case)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "辅助文件" / SOURCE_NAME)
    parser.add_argument("--key-dim", type=int)
    parser.add_argument("--value-dim", type=int)
    parser.add_argument("--dtypes", nargs="+", choices=("bfloat16", "float16"))
    parser.add_argument("--repo-test-defaults", action="store_true",
                        help="Use GDN/KDA common perf K=V=128 BF16, plus FP16 accuracy coverage")
    parser.add_argument("--resolve-varlen-counts", action="store_true",
                        help="Only after confirmation: case 25 lengths, case 26/27 cu_seqlens")
    args = parser.parse_args()
    evidence = repository_test_evidence()
    if args.repo_test_defaults:
        if args.key_dim is not None or args.value_dim is not None or args.dtypes is not None:
            parser.error("Use either --repo-test-defaults or explicit K/V/dtypes")
        for item in evidence:
            if "_perf.json" in item["file"] and any(
                    (f["K"], f["V"], f["dtype"], f["chunk_size"]) != (128, 128, "bf16", 64)
                    for f in item["families"]):
                parser.error("Repository performance definitions changed; recheck the baseline")
        args.key_dim, args.value_dim, args.dtypes = 128, 128, ["bfloat16", "float16"]
    if any(value is not None and value <= 0 for value in (args.key_dim, args.value_dim)):
        parser.error("K/V must be positive")
    source = read_source(args.source)
    cases = normalize(source, args.resolve_varlen_counts)
    config = kda_configuration()
    for case in cases:
        case["call_profile"] = "kda_performance_main"
    manifest = {
        "schema_version": 1, "operator": "chunk_gdn2_fwd", "scope": "forward_only",
        "source_file": source["source_file"], "source_sha256": source["source_sha256"],
        "fla_commit": "b0de6fc886300ef99b019591cd67abca3f77527b",
        "chunk_size": CHUNK_SIZE,
        "platforms": [
            {"name": "A2", "soc": "ascend910b", "implementation_family": "arch22"},
            {"name": "A3", "soc": "ascend910_93", "implementation_family": "arch22"},
            {"name": "A5", "soc": "ascend950", "implementation_family": "arch35"}],
        "tensor_spec": {"K": args.key_dim, "V": args.value_dim, "dtypes": args.dtypes,
                        "performance_dtypes": ["bfloat16"] if args.repo_test_defaults else args.dtypes,
                        "HK_equals_HV": True,
                        "basis": "user_requested_repository_GDN_KDA_test_inference" if args.repo_test_defaults else "explicit_arguments_or_pending"},
        "execution_contract": {"normal_path_kernel_launches": 1,
                               "six_stages_are_math_only": True},
        "repository_test_evidence": evidence,
        "kda_configuration": config,
        "call_options_status": "confirmed_follow_KDA_api_defaults_and_effective_performance_profile",
        "performance_targets": {
            "status": "user_confirmed", "speed_ratio_definition": "latency_H200 / latency_NPU",
            "scope": "all_27_cases_complete_forward_single_NPU_kernel",
            "by_soc": {"ascend910b": {"min_speed_ratio": 0.5, "max_latency_vs_H200": 2.0},
                       "ascend910_93": {"min_speed_ratio": 0.5, "max_latency_vs_H200": 2.0},
                       "ascend950": {"min_speed_ratio": 1.0, "max_latency_vs_H200": 1.0}}},
        "precision_seeds": [20261029, 20261030, 20261031],
        "varlen_count_resolution": "confirmed" if args.resolve_varlen_counts else "pending",
        "usage": "Persistent model scenario source; not an executable or accepted ATK case package",
        "cases": cases}
    for filename, data in (("model_cases.source.json", source), ("model_cases.json", manifest)):
        (CASE_DIR / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    (CASE_DIR / "MODEL_CASES.md").write_text(case_table(source, manifest))
    confirmed = sum(case["normalization_status"] == "confirmed" for case in cases)
    print(f"Saved {len(cases)} cases: {confirmed} sequence definitions confirmed; C=64; A2/A3/A5")


if __name__ == "__main__":
    main()
