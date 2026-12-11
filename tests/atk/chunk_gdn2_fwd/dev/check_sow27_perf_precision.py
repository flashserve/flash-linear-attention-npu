"""Run CT dual-reference accuracy on the exact corrected sow_27 perf inputs."""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "tests/atk/chunk_gdn2_fwd/runs/cannbot_gdn2_kda_quick_20261119_sow27_fp32_gates"
PINNED = Path('/home/liufujiang/workspace/GDN2/fla-org/flash-linear-attention-b0de6fc886300ef99b019591cd67abca3f77527b')
DEPS = Path('/home/liufujiang/workspace/GDN2/fla-org/gdn2-reference-deps')
COMMIT = 'b0de6fc886300ef99b019591cd67abca3f77527b'


def digest(t):
    return hashlib.sha256(t.contiguous().view(-1).view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def main():
    os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
    os.environ.setdefault('TRITON_ALL_BLOCKS_PARALLEL', '1')
    sys.path.insert(0, str(ROOT / 'tests/atk/chunk_gdn2_fwd/scripts'))
    sys.path.insert(0, str(PINNED))
    sys.path.insert(0, str(DEPS))
    import torch
    import torch_npu  # noqa: F401
    from cpu_reference import chunk_reference
    from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd

    device = 6
    torch.set_num_threads(8)
    torch.npu.set_device(device)
    fla = importlib.import_module('fla.ops.gdn2.chunk_fwd')
    if Path(inspect.getfile(fla.chunk_gdn2_fwd)).resolve() != PINNED / 'fla/ops/gdn2/chunk_fwd.py':
        raise RuntimeError('FLA is not the pinned checkout')
    fwd_h = importlib.import_module('fla.ops.common.backends.triton_ascend.chunk_delta_h')
    from triton.backends.ascend.compiler import NPUOptions
    if 'enable_ubuf_saving' not in NPUOptions.__dataclass_fields__:
        fwd_h._FWD_H_COMPILE.pop('enable_ubuf_saving', None)
    fwd_h._FWD_H_COMPILE['unit_flag'] = False

    case_index = 26
    torch.manual_seed(20261119 + case_index)
    case = json.loads((ROOT / 'tests/atk/chunk_gdn2_fwd/model_cases.json').read_text())['cases'][case_index]
    shape = (int(case['total_tokens']), int(case['head_num']), 128)
    cu = list(map(int, case['cu_seqlens']))
    q = torch.randn(shape, dtype=torch.bfloat16).mul_(0.05)
    k = torch.randn(shape, dtype=torch.bfloat16).mul_(0.05)
    v = torch.randn(shape, dtype=torch.bfloat16).mul_(0.05)
    g = torch.empty(shape, dtype=torch.float32).uniform_(-0.002, -0.0001)
    b = torch.rand(shape, dtype=torch.float32)
    w = torch.rand(shape, dtype=torch.float32)
    data = dict(q=q, k=k, v=v, g=g, b_gate=b, w_gate=w,
                cu_seqlens=cu, layout='TND', scale=128**-0.5, chunk_size=64,
                use_gate_in_kernel=False, safe_gate=False,
                state_v_first=False, use_exp2=True, initial_state=None)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(data, OUT / 'sow_27_precision_inputs.pt')
    cpu = chunk_reference(**data)
    torch.save(cpu[0].float(), OUT / 'sow_27_attn_out_cpu_fp64.pt')
    torch.save(cpu[1].float(), OUT / 'sow_27_final_state_cpu_fp64.pt')

    # The pinned Triton backend consumes packed tensors through a B=1 container.
    q4, k4, v4, g4, b4, w4 = [x.unsqueeze(0).npu(device) for x in (q, k, v, g, b, w)]
    cu_npu = torch.tensor(cu, dtype=torch.int64, device=f'npu:{device}')
    cu_cpu = torch.tensor(cu, dtype=torch.int64)
    # FLA's default FwdH tile for state_v_first=False overflows this host's UB
    # compiler for this short-sequence distribution. The attention output is
    # invariant to this storage convention; transpose final state back below.
    kwargs = dict(cu_seqlens=cu_npu, cu_seqlens_cpu=cu_cpu, initial_state=None,
                  scale=128**-0.5, chunk_size=64, use_gate_in_kernel=False,
                  safe_gate=False, state_v_first=True, output_final_state=True)
    fla_out = fla.chunk_gdn2_fwd(q4, k4, v4, g4, b4, w4, **kwargs)
    torch.npu.synchronize()
    torch.save(fla_out[0].squeeze(0).cpu(), OUT / 'sow_27_attn_out_fla.pt')
    torch.save(fla_out[1].transpose(-1, -2).cpu(), OUT / 'sow_27_final_state_fla.pt')

    dut = npu_chunk_gdn2_fwd(q.npu(device), k.npu(device), v.npu(device),
                             g.npu(device), b.npu(device), w.npu(device),
                             128**-0.5, layout='TND', cu_seqlens=cu_npu,
                             chunk_size=64, output_final_state=True,
                             use_gate_in_kernel=False, safe_gate=False,
                             state_v_first=False, use_exp2=True)
    torch.npu.synchronize()
    torch.save(dut[0].cpu(), OUT / 'sow_27_attn_out_dut.pt')
    torch.save(dut[1].cpu(), OUT / 'sow_27_final_state_dut.pt')
    manifest = {
        'case_id': 'sow_27', 'seed': 20261119 + case_index,
        'shape': list(shape), 'qkv_dtype': 'bfloat16', 'gate_dtype': 'float32',
        'layout': 'TND', 'cu_seqlens': cu, 'chunk_size': 64,
        'call_options': {'use_gate_in_kernel': False, 'safe_gate': False,
                         'state_v_first': False, 'use_exp2': True},
        'inputs_sha256': {name: digest(t) for name, t in
                          (('q',q),('k',k),('v',v),('g',g),('b_gate',b),('w_gate',w))},
        'fla_commit': COMMIT, 'ct_version': '0.6.1', 'device': device,
        'fla_adaptation': 'state_v_first=True for FLA FwdH UB compile; final_state transposed back; attn_out invariant',
        'scope': 'same input generator/config as corrected CANNBot sow_27 performance run'
    }
    (OUT / 'sow_27_precision_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
