"""Independent analytic checks and exact mutation-boundary checks for the CPU golden."""
import hashlib
import json
import math
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reference'))
from reference import reference
from cases import make_case, MUTABLE


def exact_bytes(lhs, rhs):
    return torch.equal(lhs.contiguous().view(torch.uint8), rhs.contiguous().view(torch.uint8))


def check_case(case):
    before = case.clone()
    output = reference(*case.arguments(), **case.attributes)
    tensors = case.tensors
    assert output.shape == tensors['g2'].shape and output.dtype == torch.bfloat16
    assert output.is_contiguous() and torch.isfinite(output).all()
    changed = {name: torch.zeros_like(raw, dtype=torch.bool) for name, raw in case.backing.items()}
    for row, page in enumerate(tensors['state_indices'].tolist()):
        first, last = tensors['query_start_loc'][row:row + 2].tolist()
        if page == 0:
            assert torch.count_nonzero(output[first:last]) == 0
        if page == 0 or first == last:
            continue
        length = last - first
        history = tensors['conv_history']
        hmask = torch.as_strided(changed['conv_history'], history.shape, history.stride(), history.storage_offset())
        hmask[page, :length + 2] = True
        selected = max(0, min(5, int(tensors['conv_num_accepted'][row]) - 1))
        expected = torch.cat((before.tensors['conv_history'][page, selected + 1:selected + 3],
                              before.tensors['qkv'][first:last]))
        assert exact_bytes(history[page, :length + 2], expected)
        for name in MUTABLE[1:]:
            tensor = tensors[name]
            mask = torch.as_strided(changed[name], tensor.shape, tensor.stride(), tensor.storage_offset())
            mask[row, :, :length, :128] = True
            assert torch.isfinite(tensor[row, :, :length, :128]).all()
    tokens = int(tensors['query_start_loc'][-1])
    assert torch.count_nonzero(output[tokens:]) == 0
    for name, raw in case.backing.items():
        untouched = ~changed[name]
        assert exact_bytes(raw[untouched], before.backing[name][untouched]), name
    return output


def analytic_one_hot(dtype):
    case = make_case((6,), state_dtype=dtype, capacity=10, pages=[3], padded=True)
    data = case.tensors
    for name in ('qkv', 'g1', 'beta', 'g2', 'conv_taps', 'conv_history', 'checkpoint', 'a_log', 'dt_bias'):
        data[name].zero_()
    data['norm_weight'].fill_(1)
    data['conv_taps'][3].fill_(1)
    packed = data['qkv'].reshape(10, 3, 96, 128)
    packed[:6, 0, :, 0] = 1
    packed[:6, 1, :, 0] = 1
    packed[:6, 2] = 1
    output = check_case(case)
    convolved = float(torch.tensor(1 / (1 + math.exp(-1)), dtype=torch.bfloat16))
    decay, h = math.exp(-2.5), 0.0
    for step in range(6):
        update = 0.5 * (convolved - h * decay)
        h = h * decay + update
        readout = float(torch.tensor(h / math.sqrt(128), dtype=torch.bfloat16))
        expected = torch.tensor(0.5 * readout / math.sqrt(readout * readout + 1e-6), dtype=torch.bfloat16)
        assert torch.equal(output[step], torch.full_like(output[step], expected))
        torch.testing.assert_close(data['correction'][0, :, step], torch.full((96, 128), update), atol=1e-7, rtol=1e-6)
        assert torch.equal(data['decay_cache'][0, :, step], torch.full((96, 128), decay, dtype=torch.bfloat16))
        expected_key = torch.zeros((96, 128), dtype=torch.bfloat16)
        expected_key[:, 0] = 1
        assert torch.equal(data['normalized_key_cache'][0, :, step], expected_key)
    return dict(kind='analytic_one_hot', dtype=str(dtype), passed=True)


def main():
    torch.set_num_threads(4)
    records = []
    for dtype in (torch.bfloat16, torch.float32):
        records.append(analytic_one_hot(dtype))
        configurations = [dict(lengths=(6,), capacity=6), dict(lengths=(6,) * 16, capacity=96),
            dict(lengths=(6,), capacity=192), dict(lengths=(6,) * 16, capacity=192),
            dict(lengths=(0, 1, 2, 5, 6), capacity=20, pages=[0, 7, 3, 9, 2], padded=True,
                 accepted=[-8, 0, 1, 6, 99]),
            dict(lengths=(6, 0, 1), capacity=32, pages=[0, 3, 2], padded=True),
            dict(lengths=(0, 0), capacity=12), dict(lengths=(0,), capacity=5),
            dict(lengths=(0,)*16, capacity=0), dict(lengths=(6,), zero_qk=True),
            dict(lengths=(1, 2, 5), padded=True, gamma_dtype=torch.bfloat16, lower_bound=-0.01)]
        for index, options in enumerate(configurations):
            case = make_case(state_dtype=dtype, seed=5311 + index, **options)
            again = case.clone()
            actual = check_case(case)
            repeated = check_case(again)
            assert exact_bytes(actual, repeated)
            for name in MUTABLE:
                assert exact_bytes(case.backing[name], again.backing[name])
            if options.get('zero_qk'):
                assert torch.count_nonzero(actual) == 0
            records.append(dict(kind='contract', dtype=str(dtype), case=index, passed=True,
                                lengths=options['lengths'], capacity=actual.shape[0], padded=options.get('padded', False)))
    report = dict(reference_sha256=hashlib.sha256((ROOT/'reference/reference.py').read_bytes()).hexdigest(),
                  torch=torch.__version__, cases=records, count=len(records), passed=True)
    target = ROOT / 'test/evidence/reference-cpu.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
