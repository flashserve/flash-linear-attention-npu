"""Serialize generated ATK cases in the format consumed by smoke/run.py."""

import json
from pathlib import Path


SMOKE_TARGETS = {"arch22": ("A2", "ascend910b"), "arch35": ("A5", "ascend950")}


def atk_input(name, dtype, value, *, marker=False, backward=False):
    return dict(name=name, type="tensor" if marker else "attr", required=True, dtype=dtype,
                shape=[1] if marker else None, range_values=value, backward=backward,
                align_32B=None, outlier_values=None)


def atk_case(case_id, name, seed, inputs, standard, *, aclnn_name=None, save_name=None):
    # Retain the ATK v2.1 serializer fields used in the published smoke cases.
    return dict(id=case_id, default_seed=seed, name=name, aclnn_name=aclnn_name,
                triton_name=None, kernel_name=None, version="v2.1", expected_error_msg=None,
                api="pytorch", api_type="fla_smoke", aclnn_api_type="aclnn_function",
                triton_api_type="triton_function", fusion_api_type="fusion_function",
                fusion_mode=None, dist_api_type="dist_function", kernel_api_type="kernel_function",
                backward=False, standard=standard, outputs=None, inputs=inputs, acl_json="",
                method_inputs=None, tensor_input=None, compute_times=None, save_name=save_name,
                uuid=None, downloaded=False, is_boundary=False, xrun_cs_name=None,
                xrun_data=None, strategy=None)


def make_group(name, reference, output, cases):
    return {
        "group": name,
        "count": len(cases),
        "reference": reference,
        "output": output,
        "require_fp64_golden": True,
        "cases": cases,
    }


def write_manifest(path, groups):
    """Keep each case on one line so changes are reviewable in Git."""
    blocks = []
    for group in groups:
        header = {key: value for key, value in group.items() if key != "cases"}
        fields = json.dumps(header, ensure_ascii=False, indent=2).removesuffix("\n}")
        rows = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in group["cases"]]
        blocks.append(fields + ',\n  "cases": [\n' + ",\n".join(rows) + "\n  ]\n}")
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("[\n" + ",\n".join(blocks) + "\n]\n")
