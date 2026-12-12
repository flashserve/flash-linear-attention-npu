"""Frozen numerical policy plus exact mutation and zero-region guards."""
import json
from pathlib import Path
import torch
from cases import MUTABLE

POLICY = json.loads((Path(__file__).resolve().parents[1] / 'reference/precision-policy.json').read_text())


def exact(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def compare_values(a, e, name):
    assert a.shape == e.shape and a.dtype == e.dtype, (name, a.shape, a.dtype, e.shape, e.dtype)
    assert torch.isfinite(a).all() and torch.isfinite(e).all(), name + ': nonfinite'
    if not a.numel():
        return {'count': 0, 'numerical': 'not_applicable'}
    spec = POLICY['dtype'][str(a.dtype).removeprefix('torch.')]
    error = (a.double() - e.double()).abs()
    ratio = float((error <= spec['atol'] + spec['rtol'] * e.double().abs()).double().mean())
    maximum = float(error.max())
    assert ratio >= POLICY['region_matched_ratio'] and maximum <= spec['max_abs_limit'], (name, ratio, maximum)
    return dict(count=a.numel(), matched_ratio=ratio, max_abs=maximum)


def check(original, actual_case, actual_output, expected_case, expected_output):
    output = actual_output.cpu()
    assert output.is_contiguous() and output.shape == expected_output.shape
    changed = {n: torch.zeros_like(t, dtype=torch.bool) for n, t in original.backing.items()}
    active, first, last = [], [], []
    rows = []
    starts = original.tensors['query_start_loc'].tolist()
    for row, page in enumerate(original.tensors['state_indices'].tolist()):
        begin, end = starts[row:row + 2]
        if not page:
            assert exact(output[begin:end], torch.zeros_like(output[begin:end]))
        if not page or begin == end:
            continue
        length = end - begin
        rows.append((row, length))
        active.extend(range(begin, end))
        first.append(begin)
        last.append(end - 1)
        history = original.tensors['conv_history']
        torch.as_strided(changed['conv_history'], history.shape, history.stride(), history.storage_offset())[page, :length + 2] = True
        for name in MUTABLE[1:]:
            tensor = original.tensors[name]
            torch.as_strided(changed[name], tensor.shape, tensor.stride(), tensor.storage_offset())[row, :, :length, :128] = True
    result = {}
    for region, indices in [('all_active', active), ('first_step', first), ('last_step', last)]:
        result['gated/' + region] = compare_values(output[indices], expected_output[indices], 'gated/' + region)
    assert exact(output[starts[-1]:], torch.zeros_like(output[starts[-1]:]))
    for name, raw in original.backing.items():
        actual_raw = actual_case.backing[name].cpu()
        assert exact(actual_raw[~changed[name]], raw[~changed[name]]), name + ': readonly or guard changed'
        if name == 'conv_history':
            assert exact(actual_raw, expected_case.backing[name]), 'history mismatch'
        elif name in MUTABLE:
            a, e = actual_case.tensors[name].cpu(), expected_case.tensors[name]
            for region, select in [('all_active', lambda l: slice(0, l)),
                                   ('first_step', lambda l: slice(0, 1)),
                                   ('last_step', lambda l: slice(l - 1, l))]:
                aa = [a[r, :, select(l), :128].reshape(-1) for r, l in rows]
                ee = [e[r, :, select(l), :128].reshape(-1) for r, l in rows]
                result[name + '/' + region] = compare_values(torch.cat(aa) if aa else a.reshape(-1)[:0],
                                                             torch.cat(ee) if ee else e.reshape(-1)[:0], name + '/' + region)
    return result
