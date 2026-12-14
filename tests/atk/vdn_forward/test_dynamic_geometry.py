# SPDX-License-Identifier: BSD-3-Clause
"""Dynamic video geometry and independent projected-text lengths on Ascend."""
import os
import unittest
from unittest.mock import patch

import torch

from scripts.cases import apply_short_conv, check, expected, make_case, on_device, short_conv_weights


class TestDynamicGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch_npu
        except ModuleNotFoundError as exc:
            if exc.name != "torch_npu":
                raise
            raise unittest.SkipTest("requires torch_npu") from exc
        if not torch.npu.is_available():
            raise unittest.SkipTest("requires an NPU")
        cls.device = torch.device("npu", int(os.getenv("VDN_TEST_DEVICE", "0")))
        torch.npu.set_device(cls.device)
        for backend in (torch.npu.matmul, torch.npu.conv):
            cls.addClassCleanup(setattr, backend, "allow_hf32", backend.allow_hf32)
            backend.allow_hf32 = False

    def call_dynamic(self, fn, *args, from_features=False, **kwargs):
        from fla_npu.ops.ascendc import _stable
        from fla_npu.ops.vdn import _manual

        expect_single = (_manual._dynamic_available(from_features)
                         and "910B" in torch.npu.get_device_name(self.device)
                         and _manual._core_counts(self.device) in ((20, 40), (24, 48)))
        previous = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            with patch.object(_stable, "_op", wraps=_stable._op) as lookup:
                out = fn(*args, **kwargs)
            if expect_single:
                name = "npu_vdn_pipeline_from_features_dynamic" if from_features else "npu_vdn_pipeline_dynamic"
                lookup.assert_called_once_with(name)
            return out
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn)

    @torch.inference_mode()
    def test_video_grids(self):
        from fla_npu.ops.vdn import vdn_forward

        cases = [(1, 64, (1, 1)), (5, 3, (128, 1)), (5, 3, (32, 64)), (3, 7, (23, 40)),
                 (2, 14, (42, 24)), (2, 1, (68, 128)), (1, 2, (128, 68)),
                 (3, 2, (128, 128)), (3, 2, (129, 131)), (2, 1, (256, 256))]
        for frames, heads, grid in cases:
            with self.subTest(frames=frames, heads=heads, grid=grid):
                case = make_case(frames, heads, grid[0] * grid[1], torch.bfloat16)
                if grid[0] * grid[1] >= 2048:
                    # Exclude only the current frame so short clips exercise the inverse.
                    window = torch.arange(frames)[:, None].expand(frames, 2).contiguous()
                    case = (*case[:5], window, case[6])
                weights = short_conv_weights(heads, torch.bfloat16)
                gold = expected(apply_short_conv(case, grid, weights))
                args = on_device(case, self.device)
                options = dict(frame_size=grid, fuse_silu=True, fuse_qk_l2norm=True,
                               short_conv={k: tuple(w.to(self.device) for w in pair)
                                           for k, pair in weights.items()})
                check(self.call_dynamic(vdn_forward, *args, delta_rule="newton_schulz", **options), gold)
                check(vdn_forward(*args, delta_rule="vdn_solve", **options), gold)

    @torch.inference_mode()
    def test_feature_index_limit(self):
        from fla_npu.ops.vdn import vdn_forward

        # Expanded views describe the index range without allocating a large clip.
        one = torch.empty(1, device=self.device, dtype=torch.bfloat16)
        q = one.expand(5, 64, 52429, 128)
        with self.assertRaisesRegex(ValueError, "32-bit element indexing"):
            vdn_forward(q, q, q, None, None, None, short_conv={"k": (one, one)})

    @torch.inference_mode()
    def test_long_frame_axis(self):
        from fla_npu.ops.vdn import vdn_forward

        case = make_case(1024, 1, 1, torch.bfloat16)
        args = on_device(case, self.device)
        check(self.call_dynamic(vdn_forward, *args, delta_rule="newton_schulz", fuse_silu=True, fuse_qk_l2norm=True),
              expected(case))

    @torch.inference_mode()
    def test_large_inverse(self):
        from fla_npu.ops.vdn._newton import inverse_correction, inverse_sub, video_schedule

        rng = torch.Generator().manual_seed(405)
        eye = torch.eye(128)
        basis, _ = torch.linalg.qr(torch.randn(128, 128, generator=rng, dtype=torch.float64))
        # Vary the video token count independently of the Gram spectral radius.
        for tokens, bound, text in ((8704, 8704, False), (65536, 8704, False), (65536, 65536, True)):
            spike = torch.zeros(128, dtype=torch.float64)
            spike[0] = bound
            values = [spike, torch.linspace(0, bound, 128, dtype=torch.float64)]
            host = torch.stack([eye + (basis * eig) @ basis.mT for eig in values]).float()
            system = host.to(self.device)
            ident = eye.to(self.device)
            x = inverse_sub(system, ident, *video_schedule(tokens))
            dx = inverse_correction(system, x, ident)
            # Video stores an FP32 inverse. Text applies both components to B.
            full = x.cpu().double() + dx.cpu().double() if text else (x + dx).cpu().double()
            residual = (host.double() @ full - eye).norm(dim=(-2, -1)) / eye.norm()
            self.assertLess(residual.max().item(), 2e-5)

    @torch.inference_mode()
    def test_text_longer_than_video(self):
        from fla_npu.ops.vdn import vdn_forward_from_features

        # Identical unit-direction keys yield an analytic state for each head.
        # Nonzero text is observable by choosing a single-frame exclusion window.
        length, heads = 65536, 7
        case = list(make_case(1, heads, 3, torch.bfloat16))
        dtype = torch.bfloat16
        text = torch.zeros(length, heads, 128, dtype=dtype)
        for head in range(heads):
            text[:, head, head] = 1
        beta = torch.ones(length, heads, dtype=dtype)
        value = torch.nn.functional.silu(torch.tensor(1., dtype=dtype)).float()
        diag = (length * value).to(dtype).float() * (0.5 / (1 + length))
        state = torch.zeros(heads, 128, 128)
        for head in range(heads):
            state[head, head, head] = diag
        case[6] = state
        case[4].fill_(0.5)
        args = on_device(case, self.device)
        zeros = lambda *shape: torch.zeros(shape, device=self.device)
        key = text.to(self.device)
        out = self.call_dynamic(
            vdn_forward_from_features, *args[:4], args[5], from_features=True, frame_mean=zeros(1, 5376), down_weight=zeros(128, 5376),
            up_weight=zeros(heads * 128, 128), dt_bias=zeros(heads * 128), a_log=zeros(heads),
            text_k=key, text_v=key, text_beta=beta.to(self.device))
        check(out, expected(case))

    @torch.inference_mode()
    def test_deterministic_prefix_after_mode_switch(self):
        from fla_npu.ops.triton.triton_core.vdn_log_prefix import log_prefix
        from triton.runtime import driver

        previous = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, previous, warn_only=warn)
        source = torch.randn((87, 7, 128), generator=torch.Generator().manual_seed(410))
        device_input = source.to(self.device)
        torch.use_deterministic_algorithms(False)
        device_input.cumsum(0)
        torch.use_deterministic_algorithms(True)
        groups = min(source.size(0), driver.active.utils.get_device_properties(self.device)["num_vectorcore"])
        offset = torch.zeros_like(source[0])
        expected_rows = [offset]
        for group in torch.tensor_split(source, groups):
            partial = torch.zeros_like(offset)
            for row in group:
                partial = partial + row
                expected_rows.append(offset + partial)
            offset = offset + partial
        expected = torch.stack(expected_rows)
        for _ in range(3):
            self.assertTrue(torch.equal(log_prefix(device_input.clone()).cpu(), expected))
