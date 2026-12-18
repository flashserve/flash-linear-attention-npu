"""Elementwise addition on the Ascend 950 vector cores."""

import catlass.tla as tla


THREADS = 256


@tla.kernel
def add_kernel(x: tla.Tensor, y: tla.Tensor, out: tla.Tensor, count: tla.Int32, blocks: tla.Int32):
    block = tla.arch.block_idx()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=THREADS):
            lane, _, _ = tla.arch.thread_idx()
            for index in tla.range(block * THREADS + lane, count, blocks * THREADS):
                out[index] = x[index] + y[index]
