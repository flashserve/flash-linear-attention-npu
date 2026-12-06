"""Reproduce the 17-token, seed-23 rounding case from the operator review."""

import argparse

import torch

from gpu_validation import (Comparison, add_options, input_digest, read_layer, save_layer, setup,
                            storage, untouched_blocks)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    args = parser.parse_args()
    device, commit = setup(args)
    generator = torch.Generator().manual_seed(23)

    def sample(shape):
        return torch.randn(shape, generator=generator) * 0.025

    base = sample((3, 2, 128, 128))
    correction = sample((3, 2, 17, 128))
    kg = sample((3, 2, 17, 2, 128))
    history = sample((3, 20, 7))
    kg[..., 0, :] = torch.nn.functional.normalize(kg[..., 0, :], dim=-1)
    kg[..., 1, :] = -kg[..., 1, :].abs()
    requests = [(1, 17, 1, 2, 8)]
    metadata = [torch.tensor(col, dtype=torch.int32, device=device) for col in zip(*requests)]
    failed = []
    for mode in range(16):
        def cast(x, bit):
            return x.to(torch.bfloat16 if mode & bit else torch.float32)

        pcw = bool(mode & 1)
        layout = "pcw" if pcw else "pwc"
        initial, corr, cache = cast(base, 1), cast(correction, 2), cast(kg, 4)
        conv = cast(history.transpose(1, 2).contiguous() if pcw else history, 8)
        state = initial.to(device)
        conv_out = conv.to(device)
        corr_device = corr.to(device)
        packed = cache.to(device).unsqueeze(0)
        key, gate = packed.unbind(-2)
        digest = input_digest(metadata, [state], [corr_device], packed, [conv_out])
        path = args.gpu_dir / "rounding" / f"mode_{mode:02d}.npz"
        if args.backend == "npu":
            expected, expected_conv = read_layer(path, 0, digest)
        commit([state], [conv_out], [corr_device], key, gate, *metadata, conv_state_layout=layout.upper())
        if args.backend == "cuda":
            save_layer(path, 0, digest, state, conv_out)
            print(f"mode={mode}: wrote CUDA output to {path}")
            continue
        stats = Comparison()
        stats.layer(0, storage(state), expected, storage(conv_out), expected_conv, storage(initial),
                    untouched_blocks(len(initial), requests))
        if not stats.report(f"mode={mode}"):
            failed.append(mode)
    print(f"failed_modes={failed}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
