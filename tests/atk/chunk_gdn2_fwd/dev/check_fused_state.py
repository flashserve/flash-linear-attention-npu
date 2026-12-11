"""Local state-stage diagnosis using captured Prepare inputs; not full acceptance."""
import argparse
import json
import math
import os
from pathlib import Path
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
import numpy as np
import torch
from prepare_dtype import storage_dtype, storage_tolerance

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
a = p.parse_args()
d = a.directory
x = torch.load(d / 'inputs.pt', weights_only=True)
dtype = storage_dtype(d)
layout = x.get('layout', 'BSND')
v = x['v']
if layout == 'BNSD': v = v.transpose(1, 2)
if layout == 'TND': v = v.unsqueeze(0)
if layout == 'NTD': v = v.transpose(0, 1).unsqueeze(0)
B, S, N, D = v.shape
cu = x.get('cu_seqlens')
bounds = [(0, lo, hi) for lo, hi in zip(cu, cu[1:])] if cu else [(b, 0, S) for b in range(B)]
chunks = sum((hi-lo+63)//64 for _, lo, hi in bounds) if cu else (S+63)//64

def read(name, shape, low=True):
    raw = torch.from_numpy(np.fromfile(d / f'{name}_dut.bin', np.uint16 if low else np.float32))
    return (raw.view(dtype).float() if low else raw).reshape(shape)

w, u, kg = (read(n, (B, N, S, D)) for n in ('w', 'u', 'kg'))
gk = read('gk', (B, N, S, D), False)
vnew = read('v_new', (B, N, S, D))
h = read('h', (B, chunks, N, D, D))
final = read('final_state', (len(bounds), N, D, D), False)
if x.get('state_v_first', False): h, final = h.transpose(-1, -2), final.transpose(-1, -2)
initial = x['initial_state'].float()
if x.get('state_v_first', False): initial = initial.transpose(-1, -2)
parts = {name: ([], []) for name in ('h', 'v_new', 'final_state')}
global_chunk = 0
for seq, (b, lo, hi) in enumerate(bounds):
    state = initial[seq].clone()
    for local_chunk, begin in enumerate(range(lo, hi, 64)):
        end = min(begin+64, hi)
        index = global_chunk if cu else local_chunk
        quantized_h = state.to(dtype).float()
        # Isolate the two local consumers: v_new reads the captured low-precision
        # H, and the state update reads the captured low-precision v_new.
        predicted_v = (u[b, :, begin:end] - w[b, :, begin:end] @ h[b, index]).to(dtype).float()
        parts['h'][0].append(h[b, index].flatten())
        parts['h'][1].append(quantized_h.flatten())
        parts['v_new'][0].append(vnew[b, :, begin:end].flatten())
        parts['v_new'][1].append(predicted_v.flatten())
        gate = gk[b, :, end-1] * (math.log(2) if x.get('use_exp2', True) else 1)
        state = gate.exp().unsqueeze(-1) * state + kg[b, :, begin:end].transpose(-1, -2) @ vnew[b, :, begin:end]
        global_chunk += 1
    parts['final_state'][0].append(final[seq].flatten())
    parts['final_state'][1].append(state.flatten())
report = {'scope': 'local FwdH diagnosis from captured Prepare/H/v_new inputs; CPU FP32 with explicit storage rounding; not independent full FP64 acceptance', 'checks': {}}
for name, (actual, expected) in parts.items():
    actual, expected = torch.cat(actual), torch.cat(expected)
    rtol, atol = (1e-5, 1e-6) if name == 'final_state' else storage_tolerance(d)
    report['checks'][name] = {'mixed_pass': torch.allclose(actual, expected, rtol=rtol, atol=atol),
        'rtol': rtol, 'atol': atol, 'max_abs_error': float((actual-expected).abs().max())}
report['success'] = all(v['mixed_pass'] for v in report['checks'].values())
(d / 'local_state_report.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
raise SystemExit(0 if report['success'] else 1)
