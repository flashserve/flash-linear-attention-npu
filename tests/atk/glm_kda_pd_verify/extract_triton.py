"""Build a standalone benchmark import from the pinned model without editing the kernels."""

import ast
import subprocess
import sys
from pathlib import Path

pin = "4310b23329f736a5b06f6fd679f8a9f7de3ed0f3"
path = "vllm_ascend/ops/triton/kda/recoverssm.py"
source = subprocess.check_output(
    ["git", "-C", sys.argv[1], "show", f"{pin}:{path}"]
).decode()
tree = ast.parse(source)
lines = source.splitlines(keepends=True)
names = {
    "_kda_inverse_norm",
    "_kda_l2_normalize",
    "_kda_gate",
    "_kda_recoverssm_verify_kernel",
    "kda_recoverssm_verify",
}
parts = [
    "# SPDX-License-Identifier: Apache-2.0\n# vllm-project/vllm-ascend " + pin,
    "import torch\nimport triton\nimport triton.language as tl\nNULL_BLOCK_ID = 0",
    "def is_950():\n    return torch.npu.get_device_name().startswith('Ascend950')",
]
for node in tree.body:
    if isinstance(node, ast.Assign) and node.targets[0].id.startswith("RECOVERSSM_"):
        parts.append(ast.get_source_segment(source, node))
    if isinstance(node, ast.FunctionDef) and node.name in names:
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        parts.append("".join(lines[first - 1 : node.end_lineno]))
        names.remove(node.name)
assert not names
parts.extend(
    [
        "from dataclasses import dataclass\nfrom collections.abc import Sequence\nfrom typing import Any, Literal",
        "def is_conv_state_dim_first(): return False",
        "def init_device_properties_triton(): pass",
        "def get_vectorcore_num(): return triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())['num_vectorcore']",
        "def get_ub_size_bytes(): return 192 * 1024",
    ]
)
for stem in ("prepare_commit_plan", "compact_conv_state"):
    helper = subprocess.check_output(
        [
            "git",
            "-C",
            sys.argv[1],
            "show",
            f"{pin}:vllm_ascend/ops/triton/mamba/{stem}.py",
        ]
    ).decode()
    for node in ast.parse(helper).body:
        if isinstance(node, ast.FunctionDef):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            parts.append(
                "".join(helper.splitlines(keepends=True)[first - 1 : node.end_lineno])
            )
        elif isinstance(node, ast.Assign):
            parts.append(ast.get_source_segment(helper, node))
for node in tree.body:
    if getattr(node, "name", "") in {
        "_accumulate_kda_commit_step",
        "_commit_kda_state_kernel",
        "KDARecoverSSMCommitContext",
    }:
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        parts.append("".join(lines[first - 1 : node.end_lineno]))
norm = subprocess.check_output(
    ["git", "-C", sys.argv[1], "show", f"{pin}:vllm_ascend/ops/triton/kda/kda.py"]
).decode()
parts.append("from triton import cdiv, next_power_of_2")
for node in ast.parse(norm).body:
    if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id.startswith(("_NORM_", "_KIMI_NORM_"))
        for t in node.targets
    ):
        parts.append(ast.get_source_segment(norm, node))
    if isinstance(node, ast.FunctionDef) and node.name in {
        "layer_norm_gated_fwd_kernel",
        "_packed_bfg_row_width",
        "rms_norm_gated",
    }:
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        parts.append(
            "".join(norm.splitlines(keepends=True)[first - 1 : node.end_lineno])
        )
Path(sys.argv[2]).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
