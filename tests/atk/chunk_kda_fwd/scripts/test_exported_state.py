"""Check the exported state directly against the token recurrence for V1 and V2."""
import unittest

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import npu_chunk_kda_fwd


def check(layout, dtype, length, dim, heads, fused=False, v_first=False, exp2=True):
    torch.manual_seed(20261202)
    packed = layout in ("TND", "NTD")
    batch = 1 if packed else 2
    cu = [0, 15, length] if packed else None
    shape = (batch, length, 2, dim)
    q, k = [torch.nn.functional.normalize(torch.randn(shape), dim=-1).to(dtype) for _ in range(2)]
    v = (torch.randn(batch, length, heads, dim) * 0.2).to(dtype)
    g = -torch.rand(v.shape) * 0.04
    beta = (torch.rand(v.shape[:-1]) * 0.5 + 0.1).bfloat16()
    init = torch.randn(2, heads, dim, dim) * 0.1

    def device(x):
        if layout in ("NTD", "BNSD"):
            x = x.transpose(1, 2)
        return (x[0] if packed else x).contiguous().npu()

    initial = (init.transpose(-1, -2) if v_first else init).contiguous().npu()
    out = npu_chunk_kda_fwd(
        *map(device, (q, k, v, g, beta)), dim ** -0.5, layout=layout, cu_seqlens=cu,
        initial_state=initial, output_final_state=True, state_v_first=v_first,
        use_qk_l2norm_in_kernel=fused, use_beta_sigmoid_in_kernel=fused,
        allow_neg_eigval=fused, use_exp2=exp2,
    )
    state = init.double()
    key, coeff = k.double(), beta.double()
    if fused:
        key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        coeff = 2.0 * coeff.sigmoid()
    key = key.repeat_interleave(heads // 2, 2)
    for seq in range(2):
        b, start, end = (0, cu[seq], cu[seq + 1]) if packed else (seq, 0, length)
        for i in range(start, end):
            state[seq] *= g[b, i].double().exp().unsqueeze(-1)
            row = key[b, i]
            r = v[b, i].double() - (row.unsqueeze(-2) @ state[seq]).squeeze(-2)
            state[seq] += row.unsqueeze(-1) * (coeff[b, i, :, None] * r).unsqueeze(-2)
    expected = state.transpose(-1, -2) if v_first else state
    result = out[1].cpu()
    ratio = torch.isclose(result, expected.float(), atol=1.53e-5, rtol=9.77e-4).float().mean()
    print(layout, dtype, length, dim, heads, fused, v_first, exp2,
          'ratio', ratio.item(), 'max_abs', (result - expected).abs().max().item(), flush=True)
    return result.dtype == torch.float32 and ratio >= 0.99


class TestExportedState(unittest.TestCase):
    def setUp(self):
        if "Ascend950" not in torch.npu.get_device_name(0):
            self.skipTest("FP32 FwdH is specific to Ascend950")

    def test_chunk_history(self):
        # Zero updates must preserve both the input and each chunk-entry snapshot.
        d = 128
        initial = torch.arange(4 * d * d, dtype=torch.float32).view(2, 2, d, d) / 128
        for dtype, exp2 in [(torch.float16, True), (torch.bfloat16, True), (torch.bfloat16, False)]:
            with self.subTest(dtype=dtype, exp2=exp2):
                x = torch.zeros(2, 2, 65, d, dtype=dtype).npu()
                out = npu_chunk_kda_fwd(
                    x, x, x, x.float(), torch.ones(2, 2, 65).npu(), d ** -0.5,
                    layout="BNSD", initial_state=initial.npu(), state_v_first=True,
                    output_final_state=True, return_intermediate_states=True,
                    disable_recompute=True, use_exp2=exp2,
                )
                self.assertTrue(torch.equal(out[1].cpu(), initial))
                self.assertTrue(torch.equal(out[9].cpu(), torch.zeros_like(x.cpu())))
                expected = initial[:, None].expand(2, 2, 2, d, d).to(dtype)
                self.assertTrue(torch.equal(out[10].cpu(), expected))

    def test_state(self):
        cases = [
            ("BSND", torch.float16, 15, 64, 2),
            ("BNSD", torch.float16, 65, 128, 4, False, True),
            ("NTD", torch.float16, 127, 64, 2, False, True),
            ("TND", torch.bfloat16, 80, 128, 2, False, True, False),
            ("BSND", torch.bfloat16, 64, 128, 2, True),
            ("BNSD", torch.bfloat16, 129, 128, 2, True, True, False),
            ("NTD", torch.bfloat16, 65, 128, 2),
            ("TND", torch.bfloat16, 127, 128, 4),
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assertTrue(check(*case))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
