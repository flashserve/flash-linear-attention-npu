#!/usr/bin/env python3
"""Check the Ascend950 gate fast path, RHS layout, GEMM and FIX slices for every valid M."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_npu_accuracy import _fused_ref, _run_one

BT, DIM, C0 = 64, 128, 16
STRIPS = 2 * DIM // C0


def pack_vb(v, beta):
    """Model one full V load, two FP32 products and the merging BF16 casts."""
    scale = beta.float().unsqueeze(-1)
    vb = torch.empty_like(v)
    for lane in (1, 0):
        vb[..., lane::2] = (v[..., lane::2].float() * scale).bfloat16()
    return vb


def check_vb_ties():
    # The products are exactly halfway between BF16 values. Check both
    # rounding directions and both signs in each lane of the destination.
    v = torch.tensor([129, 131, -129, -131] * (DIM // 4)).float() / 128
    expected = torch.tensor([194, 196, -194, -196] * (DIM // 4)).float() / 256
    rows = torch.stack((v, v.roll(1))).bfloat16()
    want = torch.stack((expected, expected.roll(1))).bfloat16()
    for dtype in (torch.bfloat16, torch.float32):
        got = pack_vb(rows, torch.full((2,), 0.75, dtype=dtype))
        torch.testing.assert_close(got, want, atol=0, rtol=0)


def pack_rhs(vb, kbg):
    """Model the VF block-stride stores and the UB to L1 transfer."""
    rows = vb.size(0)
    l1 = torch.full((STRIPS, BT, C0), float("nan"), dtype=torch.bfloat16)
    ub = torch.full((STRIPS, BT + 1, C0), float("nan"), dtype=l1.dtype)
    for half, src in zip(ub.chunk(2), (vb, kbg)):
        for row in range(rows):
            # One 256-byte register stores eight 32-byte blocks.
            half[:, row, :] = src[row].reshape(-1, C0)
    # Copy rows blocks, skip 65-rows at the source and 64-rows at the destination.
    l1[:, :rows].copy_(ub[:, :rows])
    return l1[:, :rows].transpose(0, 1).reshape(rows, 2 * DIM)


def fix_slices(acc):
    rows = acc.size(0)
    pitch = (rows + C0 - 1) // C0 * C0
    l0c = torch.full((STRIPS, pitch, C0), float("nan"))
    l0c[:, :rows] = acc.view(rows, STRIPS, C0).transpose(0, 1)
    for start in (0, DIM * pitch):
        tile = l0c.flatten().narrow(0, start, DIM * pitch).view(-1, pitch, C0)
        yield tile[:, :rows].transpose(0, 1).reshape(rows, DIM).bfloat16()


def check_decay_clamp(gk):
    # The sign specialization requires both paths to give identical FP16 inputs.
    for x in (gk, gk[:, :, -1:] - gk):
        arg = x * 0.6931471805599453
        torch.testing.assert_close(arg.clamp_min(-11).half(), arg.clamp(-11, 11).half(), atol=0, rtol=0)


def check_cpu():
    torch.manual_seed(6401)
    check_vb_ties()
    for m in range(1, BT + 1):
        q, k, v, g = torch.randn(4, 1, 1, m, DIM).bfloat16()
        beta = torch.rand(1, 1, m).bfloat16()
        a = torch.randn(1, 1, m, BT).bfloat16()
        gk, w, u, _, _ = _fused_ref(q, k, v, g, beta, a, torch.zeros(1), torch.zeros(1, DIM), BT)
        check_decay_clamp(gk)
        vb = v.float() * beta.float().unsqueeze(-1)
        kbg = k.float() * beta.float().unsqueeze(-1) * torch.exp2(gk)
        rhs = pack_rhs(pack_vb(v[0, 0], beta[0, 0]), kbg[0, 0])
        torch.testing.assert_close(rhs, torch.cat((vb, kbg), -1)[0, 0].bfloat16(), atol=0, rtol=0)
        # Use the same BF16 matmul as _fused_ref. A separate FP32 BLAS
        # implementation can round differently before the final cast.
        acc = (a[0, 0, :, :m] @ rhs).float()
        got_u, got_w = fix_slices(acc)
        for got, expected in ((got_u, u), (got_w, w)):
            torch.testing.assert_close(got, expected[0, 0], atol=0, rtol=0)
    print("CPU chunk64 gate clamp, RHS packing and both FIX slices passed for M=1..64")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", action="store_true", help="also exercise the installed Ascend950 op")
    args = parser.parse_args()
    check_cpu()
    if args.npu:
        cases = [(1, 1, 3, BT + m) for m in (1, 15, 16, 17, 31, 32, 33, 63, 64)]
        cases += [(2, 2, 8, 193), (1, 4, 4, 128)]
        for i, shape in enumerate(cases):
            if _run_one(*shape, 6401 + i):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
