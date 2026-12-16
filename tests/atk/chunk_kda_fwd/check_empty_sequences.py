#!/usr/bin/env python3
"""Compare chunk64 V2 packed outputs with and without empty state slots."""
from itertools import product

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


@torch.inference_mode()
def check_empty_sequences(layout, state_v_first, with_initial, qk_norm):
    # Leading, adjacent interior and trailing empty sequences around a chunk boundary.
    cu = (0, 0, 19, 19, 19, 84, 148, 148)
    live = [i for i, (a, b) in enumerate(zip(cu, cu[1:])) if a < b]
    heads, dim = 4, 128
    rng = torch.Generator().manual_seed(1589)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    def arrange(x):
        if layout in ("NTD", "BNSD"):
            x = x.transpose(0, 1)
        if layout in ("BSND", "BNSD"):
            x = x.unsqueeze(0)
        return x.contiguous().npu()

    shape = (cu[-1], heads, dim)
    q, k = (arrange(torch.nn.functional.normalize(rand(*shape), dim=-1).bfloat16())
            for _ in range(2))
    v = arrange(rand(*shape).bfloat16())
    g = arrange(-0.01 * rand(*shape).sigmoid())
    beta = arrange(rand(*shape[:-1]).sigmoid().bfloat16())
    state = torch.zeros(len(cu) - 1, heads, dim, dim)
    if with_initial:
        state.normal_(std=0.01, generator=rng)

    def run(offsets, initial):
        return chunk_kda_fwd(
            q, k, v, g, beta, dim ** -0.5, 64, layout=layout,
            cu_seqlens=offsets, state_v_first=state_v_first,
            initial_state=initial.npu() if with_initial else None,
            output_final_state=True, disable_recompute=True,
            use_gate_in_kernel=False, use_qk_l2norm_in_kernel=qk_norm,
        )

    actual = run(cu, state)
    reference = run(tuple(dict.fromkeys(cu)), state[live])
    for index in (0, 6, 9, 10):  # o, u, v_new, h
        torch.testing.assert_close(actual[index], reference[index], atol=0, rtol=0)
    expected = state.clone()
    expected[live] = reference[1].cpu()
    torch.testing.assert_close(actual[1].cpu(), expected, atol=0, rtol=0)


if __name__ == "__main__":
    for case in product(("TND", "NTD", "BSND", "BNSD"), (False, True), (False, True), (False, True)):
        check_empty_sequences(*case)
        print("PASS", *case, flush=True)
