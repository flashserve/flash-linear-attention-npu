#!/usr/bin/env python3
"""Check the A5 chunk64 q_hat export against independent preparation."""

import argparse

import torch
import torch_npu  # noqa: F401

from fla_npu.ops import ascendc


def check_export(offsets, repeats):
    rng = torch.Generator().manual_seed(4354)

    def sample(*shape):
        return torch.randn(1, 512, *shape, generator=rng)

    q, k, v = (sample(h, 128).bfloat16().npu() for h in (16, 16, 32))
    g = (-0.04 * torch.nn.functional.softplus(sample(32))).npu()
    beta = sample(32).sigmoid().bfloat16().float().npu()
    indices = [
        index
        for seq, (start, end) in enumerate(zip(offsets, offsets[1:]))
        for chunk in range((end - start + 63) // 64)
        for index in (seq, chunk)
    ]
    options = dict(
        chunk_size=64, cu_seqlens=offsets, chunk_indices=indices, use_qk_l2norm_in_kernel=True
    )
    # Prepare consumes BNSD inputs. The fused forward below consumes BSND.
    inputs = [x.transpose(1, 2).contiguous() for x in (q, k, v, g, beta)]
    reference = ascendc.npu_chunk_gated_delta_rule_fwd_prepare(*inputs, **options)[0]
    expected = reference.transpose(1, 2).contiguous()
    if not torch.isfinite(expected).all().item():
        raise AssertionError("Non-finite prepare output")

    mismatches = 0
    for start in range(0, repeats, 128):
        failures = []
        for _ in range(min(128, repeats - start)):
            outputs = ascendc.npu_chunk_gated_delta_rule_fwd(
                q, k, v, g, beta, layout="BSND", scale=128**-0.5, disable_recompute=True, **options
            )
            failures.append((outputs[6] != expected).any())
        mismatches += sum(torch.stack(failures).cpu().tolist())

    print(f"{offsets=} {repeats=} {mismatches=}", flush=True)
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=32768)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True)
    errors = sum(check_export(cu, args.repeats) for cu in ([0, 283, 454, 512], [0, 391, 491, 512]))
    if errors:
        raise AssertionError(f"Unexpected q_hat in {errors} calls")


if __name__ == "__main__":
    main()
