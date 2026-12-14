# SPDX-License-Identifier: BSD-3-Clause
"""Read the Atlas A2 vector bitcode module embedded in the CANN 8.5 compiler."""

import argparse
from pathlib import Path

MAGIC = b"BC\xc0\xde"


def modules(data):
    offset = data.find(MAGIC)
    while offset != -1:
        cursor = (offset + len(MAGIC)) * 8

        def read_bits(width):
            nonlocal cursor
            if cursor + width > 8 * len(data):
                raise ValueError("truncated LLVM bitstream")
            value = int.from_bytes(data[cursor // 8 : cursor // 8 + 5], "little")
            value = (value >> (cursor % 8)) & ((1 << width) - 1)
            cursor += width
            return value

        def read_vbr(width):
            value = shift = 0
            more = 1 << (width - 1)
            while True:
                piece = read_bits(width)
                value |= (piece & (more - 1)) << shift
                if piece < more:
                    return value
                shift += width - 1

        end = offset + len(MAGIC)
        while cursor + 2 <= 8 * len(data) and read_bits(2) == 1:
            read_vbr(8)
            read_vbr(4)
            cursor = (cursor + 31) // 32 * 32
            words = read_bits(32)
            cursor += words * 32
            if cursor > 8 * len(data):
                break
            end = cursor // 8
        yield data[offset:end]
        offset = data.find(MAGIC, offset + len(MAGIC))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hivmc", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    candidates = [
        m
        for m in modules(args.hivmc.read_bytes())
        if all(
            symbol in m
            for symbol in (
                b"_mlir_ciface_vmul_2d_float",
                b"_mlir_ciface_enablevc_reduce_sum_ar_float",
                b"_mlir_ciface_store_ubuf_to_gm_2d_float",
            )
        )
    ]
    if len(candidates) != 1:
        raise SystemExit(f"expected one matching module, found {len(candidates)}")
    args.output.write_bytes(candidates[0])
