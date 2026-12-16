"""Deterministic GDN backward boundary cases shared by the ATK plugins and smoke CLI."""

import argparse
import itertools
import json
from pathlib import Path

from smoke_manifest import make_group, write_manifest


OPERATORS = {
    "chunk_gated_delta_rule_bwd": "ChunkGatedDeltaRuleBwd",
    "chunk_gated_delta_rule_bwd_finalize": "ChunkGatedDeltaRuleBwdFinalize",
    "chunk_gdn_bwd_intra": "ChunkGdnBwdIntra",
}
_LENGTHS = (65, 95, 96, 97, 127, 128)
_DTYPES = ("fp32", "bf16")


def accuracy_cases(op, *, max_ratio=16):
    finalize = op == "chunk_gated_delta_rule_bwd_finalize"
    backward = op == "chunk_gated_delta_rule_bwd"
    fused_flags = op != "chunk_gdn_bwd_intra"
    gate_pairs = [(dtype, dtype) for dtype in _DTYPES] if finalize else list(itertools.product(_DTYPES, repeat=2))
    rows = []
    for group_index in range(max_ratio):
        ratio = group_index + 1
        for packed in (False, True):
            for variant, (g_dtype, beta_dtype) in enumerate(gate_pairs):
                slot = group_index + variant
                width = _LENGTHS[slot % len(_LENGTHS)]
                hk = 1 + (slot + 1) % 3
                offsets = [0, 1, 32, 32 + width, 65 + width] if packed else None
                case_id = len(rows)
                seed = 20261113 + case_id
                layout = ("TND" if packed else "BSND") if backward else "BNSD"
                spec = dict(
                    source="boundary", B=1 if packed else 2 - slot % 2,
                    HK=hk, HV=hk * ratio, T=offsets[-1] if packed else width, K=128, V=128,
                    chunk_size=64, cu_seqlens=offsets, layout=layout, dtype="bf16",
                    g_dtype=g_dtype, beta_dtype=beta_dtype, scale=128 ** -0.5, soc="ascend950",
                    route="ascendc", use_exp2=bool(group_index & 2),
                    with_state=backward and slot % 3 != 2, with_dht=backward and slot % 3 != 1,
                    state_v_first=fused_flags and (slot + int(packed)) % 2 == 0,
                    use_qk_l2norm=fused_flags and bool(group_index & 4),
                    use_beta_sigmoid=fused_flags and bool(group_index & 8), seed=seed, op=op,
                )
                mode = "varlen" if packed else "fixed"
                rows.append({
                    "id": case_id, "default_seed": seed,
                    "name": f"{op}_{case_id:04d}_boundary_g{ratio:02d}_{mode}",
                    "aclnn_name": OPERATORS[op], "version": "v2.1", "api": "pytorch",
                    "api_type": f"executor_{op}", "backward": False, "expected_error_msg": None,
                    "standard": {"acc": {"cv_fused_double_benchmark": {
                        "max_re_ratio": 5, "avg_re_ratio": 1.5, "root_mean_squared_ratio": 1.5,
                    }}, "perf": "not_key"},
                    "outputs": None, "save_name": op,
                    "inputs": [
                        dict(name="low_precision_marker", type="tensor", required=True, dtype="bf16",
                             shape=[1], range_values=[0, 0], backward=False),
                        dict(name="case_spec", type="attr", required=True, dtype="string", shape=None,
                             range_values=json.dumps(spec, separators=(",", ":")), backward=False),
                    ],
                })
    return rows

def main(op):
    parser = argparse.ArgumentParser(description=f"Generate the {op} smoke manifest.")
    parser.add_argument("--smoke-arch", choices=("arch35",), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The A5 smoke suite also runs on 26.11.0. Standalone ATK retains the wider matrix.
    rows = accuracy_cases(op, max_ratio=4)
    group = make_group(f"{op}-A5-upstream", f"executor_{op}.py", "native", rows)
    write_manifest(args.output, [group])
