"""Check Python public validation before dispatch, using CPU tensors only."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd
from fla_npu.ops.ascendc import _stable

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--report', type=Path, required=True)
a = p.parse_args()
q = torch.zeros(1, 1, 1, 64, dtype=torch.float16)
gate = torch.zeros(1, 1, 1, 64)
base = dict(q=q, k=q, v=q, g=gate, b_gate=gate, w_gate=gate, scale=64**-.5)
cases = {
    'unsupported_dimension': dict(q=q[..., :31], k=q[..., :31]),
    'unsupported_value_dimension': dict(v=q[..., :31]),
    'mixed_qk_dtype': dict(k=q.bfloat16()),
    'unsupported_qkv_dtype': dict(q=q.double(), k=q.double(), v=q.double()),
    'rank_does_not_match_layout': dict(layout='TND'),
    'unknown_layout': dict(layout='BAD'),
    'unsupported_chunk_size': dict(chunk_size=32),
    'invalid_epsilon': dict(epsilon=0),
    'mirror_without_cu': dict(cu_seqlens_cpu=torch.tensor([0, 1])),
    'mirror_mismatch': dict(cu_seqlens=[0, 1], cu_seqlens_cpu=torch.tensor([0, 2])),
    'decreasing_cu': dict(cu_seqlens=[0, 2, 1]),
    'export_h_outside_inference': dict(return_intermediate_states=True),
    'export_h_with_recompute_disabled': dict(return_intermediate_states=True, disable_recompute=True),
}
records = {}
for name, changes in cases.items():
    try:
        with torch.inference_mode(name == 'export_h_with_recompute_disabled'):
            npu_chunk_gdn2_fwd(**(base | changes))
    except (RuntimeError, ValueError) as exc:
        # A dispatch/device error would not demonstrate wrapper validation.
        assert 'npu_chunk_gdn2_fwd' in str(exc), str(exc)
        records[name] = dict(rejected=True, exception_type=type(exc).__name__, message=str(exc))
    else:
        raise AssertionError(f'{name} unexpectedly reached dispatch')


class DeviceBoundaries(torch.Tensor):
    @property
    def device(self):
        return torch.device('privateuseone')

    def tolist(self):
        raise AssertionError('The device boundaries must not be read when the mirror is supplied')

    def __iter__(self):
        raise AssertionError('The device boundaries must not be read when the mirror is supplied')


def check_dispatch(*, scale=None, safe_gate=False, lower_bound=None):
    device_cu = torch.tensor([0, 1]).as_subclass(DeviceBoundaries)
    with patch.object(_stable, '_op') as op, patch.object(_stable, '_current_stream_ptr', return_value=0):
        op.return_value.return_value = (None,) * 11
        opts = base | dict(g=gate[0], b_gate=gate[0], w_gate=gate[0], scale=scale,
                           cu_seqlens=device_cu, cu_seqlens_cpu=torch.tensor([0, 1]),
                           use_gate_in_kernel=True, safe_gate=safe_gate, lower_bound=lower_bound)
        result = npu_chunk_gdn2_fwd(**opts)
        args = op.return_value.call_args.args
        assert len(result) == 12
        assert args[9].tolist() == [0, 1] and args[10].tolist() == [0, 0]
        assert args[12] == (64 ** -.5 if scale is None else scale)
        assert args[15] == (-5.0 if lower_bound is None else lower_bound)
        # The public Stable schema ends in (bool use_bounded_gate, int stream).
        assert args[-2] is (not safe_gate and lower_bound is not None)
        assert type(args[-1]) is int and args[-1] == 0


check_dispatch()
check_dispatch(scale=0.0, lower_bound=-5.0)
check_dispatch(safe_gate=True)
check_dispatch(safe_gate=True, lower_bound=-5.0)
with patch.object(_stable, '_op') as op, patch.object(_stable, '_current_stream_ptr', return_value=0):
    op.return_value.return_value = (None,) * 11
    q32 = torch.zeros(5, 3, 48)
    v32 = torch.zeros(5, 3, 32)
    cu = [0, 0, 2, 2, 4]
    npu_chunk_gdn2_fwd(q32, q32, v32, q32.half(), q32.bfloat16(), v32,
                      layout='TND', cu_seqlens=cu, cu_seqlens_cpu=torch.tensor(cu))
    args = op.return_value.call_args.args
    assert args[9].tolist() == cu and args[10].tolist() == [1, 0, 3, 0]
    assert args[12] == 48 ** -.5
a.report.parent.mkdir(parents=True, exist_ok=True)
a.report.write_text(json.dumps(dict(success=True, scope='Python validation and arguments before dispatch',
                                    cases=records, dispatch_checks=5), indent=2) + '\n')
print('VALIDATION_CHECKS', len(records), 'DISPATCH_CHECKS', 5, 'PASS')
