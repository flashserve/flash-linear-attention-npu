"""Extract original definitions verbatim; remove only vLLM runtime imports."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'sources/model-baseline'
parts = ['# SPDX-License-Identifier: Apache-2.0\n'
         '# Generated from vllm-project/vllm-ascend a0d43a9d4a3281f7c92b75f16dbdddd179f581c4\n'
         'import torch\nimport torch_npu\nimport triton\nimport triton.language as tl\n'
         'from triton import cdiv, next_power_of_2\n'
         'from dataclasses import dataclass\nfrom collections.abc import Sequence\nfrom typing import Any, Literal\n'
         'from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update\n'
         'NULL_BLOCK_ID = 0\nPAD_SLOT_ID = -1\nHAS_TRITON = True\n'
         'def is_950(): return torch.npu.get_device_name().startswith("Ascend950")\n'
         'def is_conv_state_dim_first(): return False\n'
         'def copy_conv_state(*args, **kwargs):\n'
         '    raise RuntimeError("The frozen SD/channel-contiguous contract never uses staging")']
evidence = {}

def extract(filename, names=None, assignments=True):
    source = (SOURCE / filename).read_text(encoding='utf-8')
    lines = source.splitlines(keepends=True)
    spans = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and (names is None or node.name in names):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            segment = ''.join(lines[first - 1:node.end_lineno])
            parts.append(segment)
            spans.append(dict(name=node.name, first=first, last=node.end_lineno,
                              sha256=hashlib.sha256(segment.encode()).hexdigest()))
        elif assignments and isinstance(node, (ast.Assign, ast.AnnAssign)):
            parts.append(ast.get_source_segment(source, node))
    evidence[filename] = dict(sha256=hashlib.sha256(source.encode()).hexdigest(), definitions=spans)

extract('triton_utils.py', {'init_device_properties_triton', 'get_aicore_num', 'get_vectorcore_num', 'get_ub_size_bytes'})
extract('prepare_commit_plan.py')
extract('compact_conv_state.py')
extract('recoverssm.py')
extract('gated_rmsnorm.py', {'layer_norm_gated_fwd_kernel', 'layer_norm_gated_fwd_kernel1',
                          'layer_norm_gated_fwd', '_packed_bfg_row_width', 'rms_norm_gated'})
extract('causal_conv1d.py', {'causal_conv1d'})
output = ROOT / 'test/model_triton.py'
output.write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
evidence['generated_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
(ROOT / 'test/evidence').mkdir(parents=True, exist_ok=True)
(ROOT / 'test/evidence/model-extraction.json').write_text(json.dumps(evidence, indent=2) + '\n')
print(json.dumps(dict(output=str(output), sha256=evidence['generated_sha256'])))
