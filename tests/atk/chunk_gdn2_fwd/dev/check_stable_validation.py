"""Check Python public validation before dispatch, using CPU tensors only."""
import argparse
import json
from pathlib import Path
import torch
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--report', type=Path, required=True)
a = p.parse_args()
q = torch.zeros(1, 1, 1, 64, dtype=torch.float16)
gate = torch.zeros(1, 1, 1, 64)
base = dict(q=q, k=q, v=q, g=gate, b_gate=gate, w_gate=gate, scale=64**-.5)
cases = {
    'unsupported_dimension': dict(q=q[..., :32], k=q[..., :32], v=q[..., :32]),
    'different_value_dimension': dict(v=torch.zeros(1, 1, 1, 128, dtype=q.dtype)),
    'mixed_qk_dtype': dict(k=q.bfloat16()),
    'unsupported_qkv_dtype': dict(q=q.float(), k=q.float(), v=q.float()),
    'rank_does_not_match_layout': dict(layout='TND'),
    'unknown_layout': dict(layout='BAD'),
    'unsupported_chunk_size': dict(chunk_size=32),
    'invalid_epsilon': dict(epsilon=0),
}
records = {}
for name, changes in cases.items():
    try:
        npu_chunk_gdn2_fwd(**(base | changes))
    except (RuntimeError, ValueError) as exc:
        # A dispatch/device error would not demonstrate wrapper validation.
        assert 'npu_chunk_gdn2_fwd' in str(exc), str(exc)
        records[name] = dict(rejected=True, exception_type=type(exc).__name__, message=str(exc))
    else:
        raise AssertionError(f'{name} unexpectedly reached dispatch')
a.report.parent.mkdir(parents=True, exist_ok=True)
a.report.write_text(json.dumps(dict(success=True, scope='Python pre-dispatch validation only; no NPU precision claim', cases=records), indent=2) + '\n')
print('VALIDATION_CHECKS', len(records), 'PASS')
