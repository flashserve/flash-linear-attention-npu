# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Thirteen complete model calls for msprof: 3 warmups and 10 samples."""
import argparse

import torch
from test_chunk_kda_fwd import Case, calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, choices=[11264, 65536], required=True)
    parser.add_argument("--route", choices=["aclnn", "direct", "paired"], required=True)
    parser.add_argument("--gate-dtype", choices=["bf16", "fp32"], default="fp32")
    parser.add_argument("--beta-dtype", choices=["bf16", "fp32"], default="fp32")
    parser.add_argument("--save-intermediates", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    cu = tuple(range(0, 65537, 1024)) if args.tokens == 65536 else None
    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    reference, direct = calls(Case(tokens=args.tokens, hk=16, ratio=2, layout="BSND", cu=cu,
                                  gate_dtype=dtypes[args.gate_dtype], beta_dtype=dtypes[args.beta_dtype]),
                              disable_recompute=bool(args.save_intermediates))
    for index in range(13):
        routes = [reference, direct] if args.route == "paired" else [reference if args.route == "aclnn" else direct]
        if args.route == "paired" and index % 2:
            routes.reverse()
        for call in routes:
            result = call()
            torch.npu.synchronize()
            del result
    print("PROFILE_DONE", args.tokens, args.route, flush=True)


if __name__ == "__main__":
    main()
