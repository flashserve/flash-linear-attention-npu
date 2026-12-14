"""Public forward branch checks against independent CPU FP64; separate from FLA L1."""
import argparse, json, sys, itertools
from pathlib import Path
import torch
import torch_npu
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cpu_reference import chunk_reference
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--device', type=int, default=0)
p.add_argument('--report', type=Path, required=True)
a = p.parse_args()
torch.npu.set_device(a.device)
torch.set_num_threads(4)

# CPU diagnostic tolerances only. Do not use these as CT L1 acceptance thresholds.
policy = {'gk': dict(rtol=1e-05, atol=1e-06), 'bf16_computation_outputs_including_fp32_final_state': dict(rtol=0.008, atol=0.0005)}
tol = policy['bf16_computation_outputs_including_fp32_final_state']
records = []
torch.manual_seed(20261118)

# Dense grouped values, mixed gate dtypes and non-contiguous initial states.
gate_types = list(itertools.product([torch.bfloat16, torch.float32], repeat=3))
gate_types += [(torch.float16, torch.float16, torch.float16), (torch.float32, torch.float16, torch.float16), (torch.float16, torch.bfloat16, torch.float32)]
for (index, types) in enumerate(gate_types):
    (B, S, HK, HV, D) = (2, 65, 1, 3, 128)
    x = {name: (torch.randn(B, S, HK if name != 'v' else HV, D) * 0.05).bfloat16() for name in ['q', 'k', 'v']}
    x.update(g=(-torch.rand(B, S, HV, D) * 0.01).to(types[0]), b_gate=torch.rand(B, S, HV, D).to(types[1]), w_gate=torch.rand(B, S, HV, D).to(types[2]), scale=D ** (-0.5), layout='BSND')
    if index % 2:
        x['initial_state'] = torch.randn(B, HV, D, D) * 0.01
    expected = chunk_reference(**x)
    device = {k: v.to(f'npu:{a.device}') if torch.is_tensor(v) else v for (k, v) in x.items()}
    if 'initial_state' in device:
        base = device['initial_state']
        wide = torch.empty((*base.shape[:-1], D * 2), device=base.device, dtype=base.dtype)
        view = wide[..., ::2]
        view.copy_(base)
        device['initial_state'] = view
    result = npu_chunk_gdn2_fwd(**device, output_final_state=True)
    torch.npu.synchronize()
    assert len(result) == 12 and result[11] is device.get('initial_state')
    assert all((result[i] is None for i in [5, 6, 7, 8, 9, 10]))
    assert result[2] is not None
    checks = {}
    for slot in [0, 1, 2, 3, 4]:
        value = result[slot].cpu().double()
        gt = expected[slot]
        mask = torch.ones_like(gt, dtype=torch.bool)
        if slot in [3, 4]:
            mask.zero_()
            for start in range(0, S, 64):
                m = min(64, S - start)
                mask[:, :, start:start + m, :m] = True
        current = policy['gk'] if slot == 2 else tol
        torch.testing.assert_close(value[mask], gt[mask], **current)
        checks[str(slot)] = {'mixed_pass': True, 'max_abs_error': float((value[mask] - gt[mask]).abs().max())}
    if 'initial_state' in x:
        assert torch.equal(device['initial_state'].cpu(), x['initial_state'])
    records.append({'case': 'dense_GVA_gate_dtypes', 'gate_dtypes': list(map(str, types)), 'noncontiguous_initial_state': index % 2 == 1, 'checks': checks})

# Compare FP16 mixed gates to their explicit FP32 casts.
shape = (1, 65, 1, 64)
(q, k, v) = (torch.randn(shape, device=f'npu:{a.device}', dtype=torch.float16) * 0.05 for _ in range(3))
g = -torch.rand(shape, device=q.device, dtype=torch.float32) * 0.15
(b, w) = (torch.rand(shape, device=q.device, dtype=torch.float16) for _ in range(2))
mixed = npu_chunk_gdn2_fwd(q, k, v, g, b, w, output_final_state=True)
cast = npu_chunk_gdn2_fwd(q, k, v, g, b.float(), w.float(), output_final_state=True)
torch.npu.synchronize()
for slot in range(5):
    torch.testing.assert_close(mixed[slot].cpu(), cast[slot].cpu(), rtol=0, atol=0)
records.append({'case': 'fp16_qkv_mixed_gates_match_explicit_cast', 'success': True})
for (safe, norm, exp, lower, has_a_log) in [(False, True, True, None, True), (True, True, True, -5.0, True), (False, False, False, None, True), (False, True, True, -2.0, False), (False, False, True, -2.0, False), (True, False, True, None, False)]:
    (B, S, H, D) = (1, 65, 2, 128)
    x = {name: (torch.randn(B, S, H, D) * 0.05).bfloat16() for name in ['q', 'k', 'v']}
    x.update(g=torch.randn(B, S, H, D) * 0.3 - 2, b_gate=torch.rand(B, S, H, D), w_gate=torch.rand(B, S, H, D), A_log=torch.randn(H) * 0.1 - 1 if has_a_log else None, dt_bias=torch.randn(H * D) * 0.05, initial_state=torch.randn(B, H, D, D) * 0.01, layout='BSND', scale=D ** (-0.5), use_gate_in_kernel=True, safe_gate=safe, lower_bound=lower, use_qk_l2norm_in_kernel=norm, use_exp2=exp)
    expected = chunk_reference(**x, upstream_gate=True)
    device = {k: v.to(f'npu:{a.device}') if torch.is_tensor(v) else v for (k, v) in x.items()}
    result = npu_chunk_gdn2_fwd(**device, output_final_state=True, disable_recompute=True)
    torch.npu.synchronize()
    assert all((t is not None for t in result))
    checks = {}
    for slot in range(11):
        value = result[slot].cpu().double()
        gt = expected[slot]
        mask = torch.ones_like(gt, dtype=torch.bool)
        if slot in [3, 4]:
            mask.zero_()
            for start in range(0, S, 64):
                m = min(64, S - start)
                mask[:, :, start:start + m, :m] = True
        current = policy['gk'] if slot == 2 else tol
        torch.testing.assert_close(value[mask], gt[mask], **current)
        checks[str(slot)] = {'mixed_pass': True, 'max_abs_error': float((value[mask] - gt[mask]).abs().max())}
    records.append({'case': 'raw_gate_switches', 'safe': safe, 'norm': norm, 'exp2': exp, 'lower_bound': lower, 'has_a_log': has_a_log, 'checks': checks})

with torch.inference_mode():
    inference = npu_chunk_gdn2_fwd(**device, output_final_state=True, return_intermediate_states=True)
    torch.npu.synchronize()
    for slot in (0, 1, 10):
        torch.testing.assert_close(inference[slot].cpu().float(), result[slot].cpu().float(), **tol)
    assert all((inference[slot] is None for slot in (2, 5, 6, 7, 8, 9)))
    records.append({'case': 'inference_h_matches_saved_h', 'success': True})

# Reject an invalid dense gate before launch.
bad = dict(device)
bad['g'] = bad['g'].squeeze(0)
try:
    npu_chunk_gdn2_fwd(**bad)
except (RuntimeError, ValueError):
    records.append({'case': 'rank3_g_without_cu_rejected', 'success': True})
else:
    raise AssertionError('Gate rank was silently inferred')
a.report.parent.mkdir(parents=True, exist_ok=True)
a.report.write_text(json.dumps({'success': True, 'scope': 'CPU FP64 mixed tolerance and public output contract; does not claim fixed-FLA L1 for these extra cases', 'records': records}, indent=2) + '\n')
print('PUBLIC_CONTRACT_CHECKS', len(records), 'PASS')
