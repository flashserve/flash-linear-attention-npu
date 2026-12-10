# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Thirteen complete model calls for msprof: 3 warmups and 10 samples."""
import argparse

import torch
from test_chunk_kda_fwd import Case, calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, choices=[11264, 65536], required=True)
    parser.add_argument("--route", choices=["aclnn", "direct"], required=True)
    args = parser.parse_args()
    cu = tuple(range(0, 65537, 1024)) if args.tokens == 65536 else None
    reference, direct = calls(Case(tokens=args.tokens, hk=16, ratio=2, layout="BSND", cu=cu))
    for _ in range(13):
        result = (reference if args.route == "aclnn" else direct)()
        torch.npu.synchronize()
        del result
    print("PROFILE_DONE", args.tokens, args.route, flush=True)


if __name__ == "__main__":
    main()
