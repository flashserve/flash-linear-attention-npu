# SPDX-License-Identifier: BSD-3-Clause
"""Distributed A3 checks. Launch one worker per PE from a fresh directory."""
import argparse
import ctypes
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from test_extended import FlashKdaCpSession
import test_save_routes as routes
import test_segments as segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("dynamic", "numeric", "exact", "cache",
                                          "segments", "legacy", "handoff", "cross"))
    parser.add_argument("--protocol", choices=("auto", "db", "mr", "slice"), default="auto")
    parser.add_argument("--quota", type=int, default=0, choices=(0, 20))
    parser.add_argument("--baseline", action="store_true",
                        help="Leave the frozen build's protocol unchanged")
    options = parser.parse_args()
    pe, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    width = int(os.environ.get("LOCAL_WORLD_SIZE", min(16, world)))
    if world % 2 or not 2 <= world <= 128 or width < 1 or world % width or not 0 <= local < width:
        parser.error("use an even CP size and equally populated nodes")
    if options.suite == "numeric" and options.protocol == "auto":
        parser.error("select db, mr or slice for numeric shapes")
    if options.suite in ("segments", "legacy", "dynamic", "handoff", "cross") and options.protocol != "auto":
        parser.error("this suite uses auto")
    torch.set_num_threads(1)
    torch.npu.set_device(local)
    log = Path.cwd() / f"shmem{pe}"
    log.mkdir()
    os.environ.update(SHMEM_LOG_PATH=str(log), SHMEM_LOG_LEVEL="WARN")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if options.quota:
        runtime = ctypes.CDLL("libascendcl.so")
        for resource, limit in enumerate((options.quota, 2 * options.quota)):
            assert runtime.aclrtSetStreamResLimit(stream, resource, limit) == 0
            actual = ctypes.c_uint32()
            assert runtime.aclrtGetStreamResLimit(stream, resource, ctypes.byref(actual)) == 0
            assert actual.value == limit
    rank = pe ^ 1
    topology = tuple(i ^ 1 for i in range(world)), tuple(i // width for i in range(world))
    code = {"auto": "a", "db": "d", "mr": "m", "slice": "s"}[options.protocol]
    variant = "4" if options.baseline else "8"
    with FlashKdaCpSession(None, rank, world, width, 128, None, False,
                           os.environ["BOOTSTRAP"], topology) as session:
        if options.suite == "dynamic":
            segments.accuracy(session)
        elif options.suite == "handoff":
            routes.handoff(session)
        elif options.suite == "cross":
            routes.cross_numeric(session)
        elif options.suite == "numeric":
            routes.numeric(session, "a" + variant + code)
        elif options.suite in ("exact", "cache"):
            prefix = "v" if options.suite == "exact" else "x"
            routes.run(session, pe, stream, prefix + variant + code)
        else:
            segments.profile(session, pe, stream, "l" if options.suite == "legacy" else "p")
    print("validated", pe, flush=True)


if __name__ == "__main__":
    main()
