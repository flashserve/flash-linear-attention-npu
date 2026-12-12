"""Measure independent model/CPU discrepancies before a candidate exists."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reference'))
from reference import reference as recover_ssm_verify
from cases import make_case, MUTABLE, NAMES
from baseline import model_baseline
from compare import check
from model_triton import init_device_properties_triton, get_ub_size_bytes, get_vectorcore_num


def metrics(actual, expected):
    a, e = actual.float(), expected.float()
    assert torch.isfinite(a).all() and torch.isfinite(e).all()
    error = (a - e).abs()
    return dict(count=a.numel(), max_abs=error.max().item() if a.numel() else 0.,
                rms_error=error.square().mean().sqrt().item() if a.numel() else 0.,
                max_relative=(error / e.abs().clamp_min(1e-5)).max().item() if a.numel() else 0.,
                ratio_001=float((error <= 1e-4 + 0.01 * e.abs()).float().mean()) if a.numel() else 1.,
                ratio_002=float((error <= 5e-4 + 0.02 * e.abs()).float().mean()) if a.numel() else 1.)


def active_flat(tensor, case):
    regions = []
    starts, pages = case.tensors['query_start_loc'], case.tensors['state_indices']
    for row, page in enumerate(pages.tolist()):
        length = int(starts[row + 1] - starts[row])
        if page and length:
            regions.append(tensor[row, :, :length, :128].reshape(-1))
    return torch.cat(regions) if regions else tensor.reshape(-1)[:0]


def run(case):
    cpu, device = case.clone(), case.clone('npu:0')
    expected = recover_ssm_verify(*cpu.arguments(), **cpu.attributes)
    actual = model_baseline(*device.arguments(), **device.attributes)
    torch.npu.synchronize()
    report = {'output': metrics(actual.cpu(), expected)}
    report['policy_regions'] = check(case, device, actual, cpu, expected)
    for name in MUTABLE:
        a, e = device.tensors[name].cpu(), cpu.tensors[name]
        if name == 'conv_history':
            assert torch.equal(a, e), 'history differs from model'
        else:
            report[name] = metrics(active_flat(a, case), active_flat(e, case))
            mask = torch.zeros_like(e, dtype=torch.bool)
            starts, pages = case.tensors['query_start_loc'], case.tensors['state_indices']
            for row, page in enumerate(pages.tolist()):
                length = int(starts[row + 1] - starts[row])
                if page:
                    mask[row, :, :length, :128] = True
            assert torch.equal(a[~mask], e[~mask]), name + ' wrote inactive records'
    for name in NAMES:
        if name not in MUTABLE:
            assert torch.equal(device.backing[name].cpu(), case.backing[name]), name + ' changed'
    # History includes row/page padding and storage guards.
    assert torch.equal(device.backing['conv_history'].cpu(), cpu.backing['conv_history'])
    starts, pages = case.tensors['query_start_loc'], case.tensors['state_indices']
    assert not actual.cpu()[int(starts[-1]):].count_nonzero()
    for row, page in enumerate(pages.tolist()):
        if not page:
            assert not actual.cpu()[int(starts[row]):int(starts[row + 1])].count_nonzero()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.npu.set_device(0)
    init_device_properties_triton()
    configs = [dict(lengths=(6,)), dict(lengths=(6,) * 16),
               dict(lengths=(6,), capacity=192), dict(lengths=(6,) * 16, capacity=192),
               dict(lengths=(0, 1, 2, 5, 6), capacity=20, pages=(9, 2, 15, 4, 12),
                    accepted=(-1, 0, 1, 6, 99), padded=True),
               dict(lengths=(6, 0, 1), capacity=32, pages=(0, 9, 4), padded=True),
               dict(lengths=(0, 0), capacity=12), dict(lengths=(0,), capacity=5),
               dict(lengths=(0,)*16, capacity=0), dict(lengths=(6,), zero_qk=True),
               dict(lengths=(1, 2, 5), gamma_dtype=torch.bfloat16, lower_bound=-0.01, padded=True)]
    records = []
    for dtype in (torch.bfloat16, torch.float32):
        for index, config in enumerate(configs[:1] if args.smoke else configs):
            result = dict(dtype=str(dtype), case=index, measurements=run(make_case(state_dtype=dtype, **config)))
            records.append(result)
            print(json.dumps(result), flush=True)
    result = dict(cpu_reference_sha256=hashlib.sha256((ROOT / 'reference/reference.py').read_bytes()).hexdigest(),
                  model_sha256=hashlib.sha256((ROOT / 'test/model_triton.py').read_bytes()).hexdigest(),
                  device=torch.npu.get_device_name(), ub_bytes=get_ub_size_bytes(),
                  vector_cores=get_vectorcore_num(), torch=torch.__version__, cases=records)
    (ROOT / 'test/evidence/model-calibration.json').write_text(json.dumps(result, indent=2) + '\n')
