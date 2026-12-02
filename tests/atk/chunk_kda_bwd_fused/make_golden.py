#!/usr/bin/env python3
"""Generate saved-cache inputs and float32 golden for the fused reference."""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = runpy.run_path(str(HERE / 'kda_reference.py'))
DEFAULT_OUT = HERE.parent.parent.parent / 'outputs/cand_005/tests/vectors'


def bf16(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def bf16_roundtrip(values):
    return (bf16(values).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def fp32_roundtrip(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--heads', type=int, default=1)
    parser.add_argument('--tokens', type=int, default=256)
    parser.add_argument('--chunk-size', type=int, choices=(32, 64), default=32)
    parser.add_argument('--seed', type=int, default=20261118)
    parser.add_argument('--a-log', type=float, default=-0.3)
    parser.add_argument('--raw-g-center', type=float, default=0.0)
    parser.add_argument('--lower-bound', type=float, default=-5.0)
    parser.add_argument('--input-std', type=float, default=0.1)
    parser.add_argument('--scale', type=float, default=None,
                        help='forward qg/Aqk scale; default 1/sqrt(128)')
    parser.add_argument('--atk-dist', action='store_true')
    parser.add_argument('--no-dt-bias', action='store_true')
    args = parser.parse_args()
    group_tokens = 2 * args.chunk_size
    if args.heads <= 0 or args.tokens <= 0 or args.tokens % group_tokens != 0:
        parser.error(
            f'heads must be positive and tokens must be a positive multiple of {group_tokens}')

    rng = np.random.default_rng(args.seed)
    chunk, kdim, vdim = args.chunk_size, 128, 128
    scale = kdim ** -0.5 if args.scale is None else args.scale
    def sample(shape):
        if args.atk_dist and rng.random() < 0.5:
            return rng.uniform(-5.0, 5.0, size=shape)
        return rng.normal(scale=args.input_std, size=shape)
    heads = []
    for _ in range(args.heads):
        values = dict(
            q=sample((args.tokens, kdim)),
            k=sample((args.tokens, kdim)),
            v=sample((args.tokens, vdim)),
            beta=sample(args.tokens),
            raw_g=sample((args.tokens, kdim)) + args.raw_g_center,
            a_log=np.array(args.a_log, dtype=np.float64),
            dt_bias=(np.zeros(kdim) if args.no_dt_bias else sample(kdim)),
        )
        for name in ('q', 'k', 'v', 'beta', 'raw_g'):
            values[name] = bf16_roundtrip(values[name])
        for name in ('a_log', 'dt_bias'):
            values[name] = fp32_roundtrip(values[name])
        do = bf16_roundtrip(sample((args.tokens, vdim)))
        output, caches, _ = REF['forward'](**values, chunk=chunk, scale=scale,
                                          lower_bound=args.lower_bound)
        grads = REF['backward'](do, caches, values['a_log'], values['dt_bias'],
                                scale=scale, lower_bound=args.lower_bound)
        quantized = [
            {name: (fp32_roundtrip(value) if name == 'gk' else bf16_roundtrip(value))
             for name, value in cache.items()}
            for cache in caches
        ]
        benchmark = REF['backward'](do, quantized, values['a_log'], values['dt_bias'],
                                    scale=scale, lower_bound=args.lower_bound)
        heads.append(dict(values=values, do=do, output=output,
                          caches=caches, grads=grads, benchmark=benchmark))

    def stack_values(name):
        return np.stack([head['values'][name] for head in heads])

    def stack_caches(name):
        if name == 'h':
            return np.stack([
                np.stack([cache[name] for cache in head['caches']])
                for head in heads
            ]).transpose(1, 0, 2, 3)
        return np.stack([
            np.concatenate([cache[name] for cache in head['caches']], axis=0)
            for head in heads
        ])

    inputs = {name: stack_values(name)
              for name in ('q', 'k', 'v', 'beta', 'raw_g', 'a_log')}
    if not args.no_dt_bias:
        inputs['dt_bias'] = stack_values('dt_bias')
    inputs['do'] = np.stack([head['do'] for head in heads])
    for name in ('gk', 'aqk', 'akk', 'qg', 'kg', 'w', 'u', 'v_new', 'h'):
        inputs[name] = stack_caches(name)
    # Match the forward Prepare contract: round qg to BF16 first, then apply
    # the FP32 scale and round qgScaled to BF16 again. Keep qg for golden math.
    inputs['qg_scaled'] = bf16_roundtrip(
        np.float32(scale) * bf16_roundtrip(inputs['qg']))
    grads = {name: np.stack([head['grads'][name] for head in heads])
             for name in heads[0]['grads']}
    benchmark = {name: np.stack([head['benchmark'][name] for head in heads])
                 for name in heads[0]['benchmark']}

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'golden.npz', **inputs, **grads,
                        scale=np.array(scale),
                        output=np.stack([head['output'] for head in heads]))
    manifest = {'scale': scale, 'B': 1, 'H': args.heads, 'T': args.tokens,
                'chunk_size': chunk, 'group_tokens': group_tokens,
                'Nc': args.tokens // chunk, 'K': kdim, 'V': vdim,
                'dt_bias': not args.no_dt_bias, 'seed': args.seed,
                'inputs': {}, 'golden': {}}
    for name, array in inputs.items():
        if name in ('a_log', 'dt_bias', 'gk'):
            dtype, data = 'float32', np.asarray(array, dtype=np.float32)
        else:
            dtype, data = 'bfloat16', bf16(array)
        path = out / f'{name}.{dtype}.bin'
        data.tofile(path)
        manifest['inputs'][name] = {'file': path.name, 'dtype': dtype,
                                    'shape': list(array.shape)}
    for name, array in grads.items():
        if args.no_dt_bias and name == 'dbias':
            continue
        path = out / f'golden_{name}.float32.bin'
        np.asarray(array, dtype=np.float32).tofile(path)
        manifest['golden'][name] = {'file': path.name, 'dtype': 'float32',
                                    'shape': list(array.shape)}
    for name, array in benchmark.items():
        if args.no_dt_bias and name == 'dbias':
            continue
        path = out / f'benchmark_{name}.float32.bin'
        np.asarray(array, dtype=np.float32).tofile(path)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
