"""Whole KV256 regression using the frozen CPU reference and tolerance.

Run with a freshly built split OPP/wheel and the original FLA CPU reference:
    python tests/atk/chunk_kda_fwd/check_kv256_overall.py OUTPUT_DIRECTORY
An older aa29058 wheel is not validation of this extraction.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import traceback

import torch
import torch_npu  # noqa: F401 -- registers the NPU device

from fla_npu.ops.ascendc import npu_chunk_kda_fwd
from fla.ops.kda.naive import naive_recurrent_kda
from fla.utils import assert_close, get_err_ratio
from fla.utils.ascend_ub_manager import get_ub_manager
from fla.utils.env import FLA_CI_ENV


def make_inputs(dtype, packed, save):
    torch.manual_seed(902)
    gate_types = [
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
    ]
    gtype, btype = gate_types[int(packed) * 2 + int(save)]
    tokens, heads, dim = 65, 3, 256
    cu = [0, 0, 1, 1, 34, 65, 65] if packed else [0, tokens]
    shape = (tokens, heads) if packed else (1, tokens, heads)
    host = dict(
        q=torch.randn((*shape, dim), dtype=dtype),
        k=torch.randn((*shape, dim), dtype=dtype),
        v=torch.randn((*shape, dim), dtype=dtype),
        g=torch.full((*shape, dim), -.02, dtype=gtype),
        beta=torch.rand(shape, dtype=btype),
        h0=torch.randn((len(cu) - 1, heads, dim, dim), dtype=torch.float32) * .03,
    )
    return host, cu


def reference(host, cu, packed):
    q_norm = torch.nn.functional.normalize(host['q'], p=2, dim=-1)
    k_norm = torch.nn.functional.normalize(host['k'], p=2, dim=-1)
    outputs, states = [], []
    with torch.no_grad():
        for seq, (start, end) in enumerate(zip(cu[:-1], cu[1:])):
            if start == end:
                states.append(host['h0'][seq:seq + 1].clone())
                continue

            def span(tensor):
                return tensor[start:end].unsqueeze(0) if packed else tensor[:, start:end]

            out, ht = naive_recurrent_kda(
                span(q_norm), span(k_norm), span(host['v']),
                span(host['g']), span(host['beta']), scale=256**-.5,
                initial_state=host['h0'][seq:seq + 1], output_final_state=True,
            )
            outputs.append(out.squeeze(0) if packed else out)
            states.append(ht)
    return torch.cat(outputs, dim=0 if packed else 1), torch.cat(states)


def raw_bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


def run_case(dtype, packed, save, dest):
    host, cu = make_inputs(dtype, packed, save)
    expected_o, expected_ht = reference(host, cu, packed)
    device = {name: tensor.npu() for name, tensor in host.items()}
    options = dict(
        layout='TND' if packed else 'BSND', initial_state=device['h0'],
        output_final_state=True, disable_recompute=save,
        use_qk_l2norm_in_kernel=True,
    )
    if packed:
        options['cu_seqlens'] = torch.tensor(cu, dtype=torch.int64, device='npu')
    checks, exceptions, cpu = {}, {}, []
    try:
        result = npu_chunk_kda_fwd(
            *[device[name] for name in ('q', 'k', 'v', 'g', 'beta')],
            scale=256**-.5, **options,
        )
        torch.npu.synchronize()
        cpu = [None if tensor is None else tensor.cpu().contiguous() for tensor in result]
        for name, expected, actual in [('o', expected_o, cpu[0]), ('ht', expected_ht, cpu[1])]:
            try:
                assert_close('original_CPU.' + name, expected, actual, .005)
                checks[name] = dict(passed=True, ratio=get_err_ratio(expected, actual))
            except Exception as exc:
                checks[name] = dict(
                    passed=False, error=str(exc), ratio=get_err_ratio(expected, actual),
                )
        expected_slots = list(range(12)) if save else [0, 1, 2, 3, 4, 11]
        assert [i for i, tensor in enumerate(result) if tensor is not None] == expected_slots
        assert len(result) == 12
        assert result[-1] is device['h0']
        assert result[1].data_ptr() != device['h0'].data_ptr()
        assert result[0].dtype == dtype
        assert result[1].dtype == torch.float32
        for index in range(2, 11):
            if result[index] is not None:
                assert result[index].dtype == torch.float32, index
                assert torch.isfinite(result[index]).all().item(), index
        for name, tensor in host.items():
            assert torch.equal(raw_bytes(tensor), raw_bytes(device[name].cpu())), name
        checks['all_inputs_unchanged_alias_contract'] = dict(passed=True)
        if packed:
            checks['empty_ht_bits'] = dict(passed=all(
                torch.equal(raw_bytes(cpu[1][i]), raw_bytes(host['h0'][i]))
                for i, (start, end) in enumerate(zip(cu[:-1], cu[1:])) if start == end
            ))
    except Exception:
        exceptions['run'] = traceback.format_exc()
    name = 'K256V256-' + str(dtype).split('.')[-1]
    name += '-packed' if packed else '-dense'
    name += '-save' if save else '-recompute'
    torch.save(dict(
        inputs=host, cu=cu, expected_o=expected_o, expected_ht=expected_ht, outputs=cpu,
    ), dest / (name + '.pt'))
    row = dict(
        name=name, dtype=str(dtype), packed=packed, save=save,
        g_dtype=str(host['g'].dtype), beta_dtype=str(host['beta'].dtype),
        input_sha256={
            key: hashlib.sha256(raw_bytes(value).numpy().tobytes()).hexdigest()
            for key, value in host.items()
        },
        checks=checks, exceptions=exceptions,
        present_slots=[i for i, tensor in enumerate(cpu) if tensor is not None],
        passed=not exceptions and all(check['passed'] for check in checks.values()),
    )
    print(name, row['passed'], checks, exceptions, flush=True)
    return row


def main():
    assert not FLA_CI_ENV, 'precision validation must not enable FLA_CI_ENV'
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ.get('NPU_DEVICE_ID', '0')))
    assert get_ub_manager().ub_capacity_bytes == 196608
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for dtype, packed, save in itertools.product(
        [torch.float16, torch.bfloat16, torch.float32], [False, True], [False, True],
    ):
        rows.append(run_case(dtype, packed, save, dest))
        (dest / 'RESULT.json').write_text(json.dumps(dict(rows=rows, partial=True), indent=2))
    (dest / 'RESULT.json').write_text(json.dumps(dict(
        rows=rows, partial=False, FLA_CI_ENV=False, ratio=.005, atol=1e-6,
        scope='12 KV256 cases: three QKV dtypes x SAVE/FORWARD x dense/mixed-empty packed, T65 tail',
        identity='source/build/installed provider must be recorded separately',
    ), indent=2))
    assert all(row['passed'] for row in rows), 'KV256 whole-interface regression failed'


if __name__ == '__main__':
    main()
