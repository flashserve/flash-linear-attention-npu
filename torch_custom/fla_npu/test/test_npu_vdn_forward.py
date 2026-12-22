# SPDX-License-Identifier: BSD-3-Clause
"""Public wheel smoke test for the fused video delta-network forward."""

import os
import unittest

import torch


class TestVDNForward(unittest.TestCase):
    @torch.inference_mode()
    def test_full_window_projected_text(self):
        import torch_npu  # noqa: F401 - register the NPU backend
        from fla_npu.ops.ascendc import vdn_forward_from_features

        device = torch.device("npu", int(os.environ.get("TEST_DEVICE_ID", 0)))
        if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
            self.skipTest("requires Ascend 910B or 910C")
        for backend in (torch.npu.matmul, torch.npu.conv):
            self.addCleanup(setattr, backend, "allow_hf32", backend.allow_hf32)
            backend.allow_hf32 = False
        with torch.npu.device(device):
            q = torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16, device=device)
            q[..., 0] = 1
            beta = torch.ones(1, 1, 1, dtype=q.dtype, device=device)

            def zeros(*shape):
                return torch.zeros(shape, dtype=torch.float32, device=device)

            out = vdn_forward_from_features(
                q,
                q,
                q,
                beta,
                torch.tensor([[0, 0]]),
                frame_mean=zeros(1, 128),
                down_weight=zeros(128, 128),
                up_weight=zeros(128, 128),
                dt_bias=zeros(128),
                a_log=zeros(1),
                text_k=q[0],
                text_v=q[0],
                text_beta=beta[0],
            )
        # Both window boundaries contribute 1/2 of the same seed. The one
        # text key gives a diagonal Gram entry of 2 and a seed of SiLU(1)/4.
        gold = torch.zeros(q.shape, dtype=q.dtype)
        gold[..., 0] = torch.nn.functional.silu(torch.ones((), dtype=q.dtype)) * 0.25
        torch.testing.assert_close(out.cpu(), gold, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
