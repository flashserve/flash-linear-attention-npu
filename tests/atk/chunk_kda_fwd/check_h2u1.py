"""Ascend950 chunk32 regression. Requesting final state forces the original schedule."""

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


def check(length: int) -> None:
    shape = (1, 64, length, 128)
    q, k, v = [(torch.randn(shape) * scale).bfloat16() for scale in (0.09, 0.09, 0.05)]
    q[0, 0, 0].zero_()
    q[0, 0, 50] *= 1e-4
    k[0, 1, 33].zero_()
    g = torch.randn(shape) * 1.25
    beta = 1.5 + 0.35 * torch.randn(shape[:-1])
    inputs = [x.npu() for x in (q, k, v, g, beta)]
    options = dict(
        layout="BNSD", safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
        A_log=(0.12 * torch.randn(64)).npu(), dt_bias=(-3 + 1.65 * torch.randn(64 * 128)).npu(),
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, epsilon=1e-6,
        disable_recompute=False, return_intermediate_states=False, state_v_first=False,
    )
    scale = 128 ** -0.5
    actual = chunk_kda_fwd(*inputs, scale, 32, output_final_state=False, **options)
    control = chunk_kda_fwd(*inputs, scale, 32, output_final_state=True, **options)
    assert actual[1] is None and control[1] is not None
    out, expected = actual[0].float().cpu(), control[0].float().cpu()
    assert out.shape == (1, length, 64, 128)
    assert torch.isfinite(out).all() and out[0, 0, 0].count_nonzero() == 0
    if length % 128:
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
    else:
        # Different BF16 rounding points in the paired and single-head schedules.
        torch.testing.assert_close(out, expected, atol=3e-4, rtol=0.02)


if __name__ == "__main__":
    torch.manual_seed(20261214)
    for tokens in (128, 129, 384, 4096):
        check(tokens)
