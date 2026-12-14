"""Check all six last-contiguous views and untouched storage on Ascend 950."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu

from cases import STRIDED, make_case, restride
from check_native import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.npu.set_device(0)
    from fla_npu.ops.ascendc import npu_glm_kda_pd_verify
    batches = [1] if args.smoke else [1, 12, 16, *range(2, 12), 13, 14, 15]
    configs = [('padded', dict(lengths=(6,) * b)) for b in batches]
    if not args.smoke:
        configs.extend([
            ('permuted', dict(lengths=(6,) * b)) for b in (1, 12, 16)
        ])
        configs.extend([
            (layout, dict(lengths=(0, 1, 2, 5, 6), capacity=192,
                          pages=(9, 0, 4, 2, 7), accepted=(-1, 0, 1, 6, 99)))
            for layout in ('padded', 'permuted')
        ])
        configs.append(('permuted', dict(lengths=(0,) * 16, capacity=0)))
        configs.extend([('reversed', dict(lengths=(6,) * b)) for b in (1, 12, 16)])
    records = []
    for dtype in (torch.float32, torch.bfloat16):
        for layout, config in configs:
            case = restride(make_case(state_dtype=dtype, **config), layout)
            info = dict(dtype=str(dtype), layout=layout, batch=len(config['lengths']),
                        lengths=config['lengths'], capacity=case.tensors['qkv'].shape[0],
                        views={n: dict(shape=list(case.tensors[n].shape),
                                       strides=list(case.tensors[n].stride()),
                                       offset=case.tensors[n].storage_offset()) for n in STRIDED})
            print('starting', dtype, layout, config, flush=True)
            info.update(passed=True, measurements=run(case, npu_glm_kda_pd_verify))
            records.append(info)
            print('passed', dtype, layout, info['batch'], flush=True)
    output = Path(__file__).with_name('evidence')
    output.mkdir(exist_ok=True)
    (output / ('strided-smoke.json' if args.smoke else 'strided-full.json')).write_text(
        json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
