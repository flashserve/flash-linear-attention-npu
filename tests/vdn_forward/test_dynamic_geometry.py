# SPDX-License-Identifier: BSD-3-Clause
"""Dynamic video geometry and independent projected-text lengths on Ascend."""

import os
import unittest
from unittest.mock import patch

import torch

from scripts.cases import check, expected, make_case, projected_case


class TestDynamicGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch_npu  # noqa: F401 - register the NPU backend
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

    def setUp(self):
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )

    def call_dynamic(self, *args, **kwargs):
        from fla_npu.ops.ascendc import _stable
        from fla_npu.ops.vdn import vdn_forward_from_features

        op = _stable._op("npu_vdn_forward")
        with patch.object(_stable, "_op", return_value=unittest.mock.Mock(wraps=op)) as lookup:
            out = vdn_forward_from_features(*args, **kwargs)
        lookup.assert_called_with("npu_vdn_forward")
        lookup.return_value.assert_called_once()
        return out

    @torch.inference_mode()
    def test_projection_dtypes(self):
        # Round every projection input once. Re-express the same values as
        # FP32 or BF16 independently to exercise every host dtype mask.
        args, kwargs, _ = projected_case(5, 3, (3, 5), 19, self.device)
        names = ("frame_mean", "down_weight", "up_weight", "dt_bias", "a_log")
        rounded = [kwargs[name].to(torch.bfloat16) for name in names]
        reference = None
        for mask in range(32):
            with self.subTest(mask=mask):
                for i, name in enumerate(names):
                    kwargs[name] = rounded[i] if mask & (1 << i) else rounded[i].float()
                result = self.call_dynamic(*args, **kwargs).cpu().view(torch.int16)
                if reference is None:
                    reference = result
                    self.assertGreater(reference.count_nonzero().item(), 0)
                self.assertTrue(torch.equal(result, reference))

    @torch.inference_mode()
    def test_video_grids(self):
        cases = [
            (1, 64, (1, 1)),
            (5, 3, (128, 1)),
            (5, 3, (32, 64)),
            (3, 7, (23, 40)),
            (2, 14, (42, 24)),
            (2, 1, (68, 128)),
            (3, 1, (1, 7792)),
            (3, 1, (1, 7793)),
            (1, 2, (128, 68)),
            (3, 2, (128, 128)),
            (3, 2, (129, 131)),
            (2, 1, (256, 256)),
            (7, 2, (3, 5)),
            (1024, 1, (1, 1)),
        ]
        for frames, heads, grid in cases:
            with self.subTest(frames=frames, heads=heads, grid=grid):
                tile = 4 if (frames, grid) == (7, (3, 5)) else None
                args, kwargs, gold = projected_case(
                    frames, heads, grid, 3, self.device, convolution=frames != 1024, frame_tile=tile
                )
                self.assertGreater(gold.count_nonzero().item(), 0)
                check(self.call_dynamic(*args, **kwargs), gold)

    @torch.inference_mode()
    def test_grid_and_panel_tails(self):
        for frames, heads, grid, tile in (
            (13, 3, (27, 15), 8),
            (13, 3, (27, 30), 8),
            (13, 3, (54, 30), 8),
            (11, 5, (27, 31), 4),
            (3, 1, (7681, 1), 2),
            (129, 1, (3, 1), 1),
        ):
            with self.subTest(frames=frames, heads=heads, grid=grid, tile=tile):
                args, kwargs, gold = projected_case(
                    frames, heads, grid, 1, self.device, convolution=True, frame_tile=tile
                )
                check(self.call_dynamic(*args, **kwargs), gold)

    @torch.inference_mode()
    def test_packed_frame_slices(self):
        args, kwargs, gold = projected_case(5, 3, (3, 7), 11, self.device)
        sliced = []
        for tensor in args[:3]:
            # A frame slice has a nonzero storage offset before the model's H/S transpose.
            packed = tensor.transpose(1, 2)
            storage = torch.cat((packed[:1], packed), dim=0)
            view = storage[1:].transpose(1, 2)
            self.assertGreater(view.storage_offset(), 0)
            sliced.append(view)
        actual = self.call_dynamic(*sliced, *args[3:], **kwargs)
        check(actual, gold)
        self.assertTrue(actual.is_contiguous())
        reference = self.call_dynamic(*args, **kwargs)
        self.assertTrue(torch.equal(actual.cpu().view(torch.int16), reference.cpu().view(torch.int16)))

    @torch.inference_mode()
    def test_incomplete_optional_groups(self):
        from fla_npu.ops.ascendc import npu_vdn_forward

        args, kwargs, _ = projected_case(3, 2, (3, 5), 7, self.device)
        required = (*args[:4], args[4].to(self.device))
        projection = {name: kwargs[name] for name in ("frame_mean", "down_weight", "up_weight", "dt_bias", "a_log")}
        conv = kwargs["short_conv"]
        groups = (
            dict(text_k=kwargs["text_k"], text_v=kwargs["text_v"], text_beta=kwargs["text_beta"].T),
            dict(k_spatial=conv["k"][0], k_temporal=conv["k"][1], v_spatial=conv["v"][0], v_temporal=conv["v"][1]),
        )
        for group in groups:
            for name, tensor in group.items():
                for partial in ({name: tensor}, {k: v for k, v in group.items() if k != name}):
                    with self.subTest(present=list(partial)):
                        with self.assertRaisesRegex((RuntimeError, ValueError), "together"):
                            npu_vdn_forward(*required, **projection, **partial, grid_h=3, grid_w=5)

    @torch.inference_mode()
    def test_rejects_invalid_inputs(self):
        from fla_npu.ops.vdn import vdn_forward_from_features

        args, kwargs, _ = projected_case(3, 2, (3, 5), 0, self.device)
        with self.assertRaisesRegex(ValueError, "power of two"):
            vdn_forward_from_features(*args, **dict(kwargs, frame_tile=3))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            bias = torch.empty((128, 2), device=self.device).transpose(0, 1)
            vdn_forward_from_features(*args, **dict(kwargs, dt_bias=bias))
        bad_bounds = torch.tensor([[0, 0], [2, 2], [2, 2]])
        with self.assertRaisesRegex(ValueError, "bounds"):
            vdn_forward_from_features(*args[:4], bad_bounds, **kwargs)
        with self.assertRaisesRegex(ValueError, "frame_size"):
            vdn_forward_from_features(*args, **dict(kwargs, frame_size=(3, 6)))

    @torch.inference_mode()
    def test_vector_normalization_and_tail(self):
        # A one-token text state with only channel zero active makes the
        # readout a scalar multiple of the normalized query. Include a single
        # valid row after the 64-token tile and values below the L2 floor.
        dtype = torch.bfloat16
        x = torch.zeros((1, 1, 65, 128), dtype=dtype)
        x[0, 0, (1, 2, 32, 63, 64), 0] = torch.tensor([1.0, -(2**-23), -1.0, 0.0, 2**-23], dtype=dtype)
        q = x.to(self.device)
        text = torch.zeros((1, 1, 128), dtype=dtype, device=self.device)
        text[..., 0] = 1
        _, k, v, beta, _, bounds, _ = make_case(1, 1, 65, dtype, text=False)
        # Zero projection and log rate give alpha = exp(-softplus(0)) = 1/2.
        # The forward and backward contributions then sum to one text state.
        projection = torch.zeros((128, 128), dtype=dtype, device=self.device)
        result = self.call_dynamic(
            q,
            k.to(self.device),
            v.to(self.device),
            beta.to(self.device),
            bounds,
            frame_mean=torch.zeros((1, 128), device=self.device),
            down_weight=projection,
            up_weight=projection,
            dt_bias=torch.zeros(128, device=self.device),
            a_log=torch.zeros(1, device=self.device),
            text_k=text,
            text_v=text,
            text_beta=torch.ones((1, 1), dtype=dtype, device=self.device),
        )
        # For K = e0 and beta = 1, the inverse contributes 1/2, and the
        # projected text state includes a second factor of 1/2.
        silu = torch.nn.functional.silu(x.float()).to(dtype)
        length = silu.float().norm(dim=-1, keepdim=True).to(dtype).clamp_min(1e-6)
        normalized = (silu.float() / length.float()).to(dtype)
        scale = torch.nn.functional.silu(torch.tensor(1.0, dtype=dtype)).float() * 0.25
        gold = (normalized.float() * scale).to(dtype)
        torch.testing.assert_close(result.cpu(), gold, rtol=0, atol=0)

    @torch.inference_mode()
    def test_text_longer_than_video(self):
        # Identical unit-direction keys yield an analytic state for each head.
        # Nonzero text is observable by choosing a single-frame exclusion window.
        length, heads = 65536, 7
        case = list(make_case(1, heads, 3, torch.bfloat16))
        dtype = torch.bfloat16
        text = torch.zeros(length, heads, 128, dtype=dtype)
        for head in range(heads):
            text[:, head, head] = 1
        beta = torch.ones(length, heads, dtype=dtype)
        value = torch.nn.functional.silu(torch.tensor(1.0, dtype=dtype)).float()
        diag = (length * value).to(dtype).float() * (0.5 / (1 + length))
        state = torch.zeros(heads, 128, 128)
        for head in range(heads):
            state[head, head, head] = diag
        case[6] = state
        case[4].fill_(0.5)
        args = (*[x.to(self.device) for x in case[:4]], case[5])

        def zeros(*shape):
            return torch.zeros(shape, device=self.device)

        key = text.to(self.device)
        out = self.call_dynamic(
            *args,
            frame_mean=zeros(1, 5376),
            down_weight=zeros(128, 5376),
            up_weight=zeros(heads * 128, 128),
            dt_bias=zeros(heads * 128),
            a_log=zeros(heads),
            text_k=key,
            text_v=key,
            text_beta=beta.to(self.device),
        )
        check(out, expected(case))

    @torch.inference_mode()
    def test_singleton_text_stride_on_device(self):
        device = self.device
        rng = torch.Generator().manual_seed(1394)

        def tensor(*shape):
            return torch.randn(*shape, generator=rng).bfloat16().to(device)

        for length, heads in ((1, 2), (3, 1)):
            with self.subTest(length=length, heads=heads), torch.npu.device(device):
                torch.use_deterministic_algorithms(True)
                case = make_case(3, heads, 17, torch.bfloat16, seed=1394)
                args = (*[x.to(device) for x in case[:4]], case[5])
                opt = dict(
                    frame_mean=tensor(3, 128),
                    down_weight=tensor(128, 128),
                    up_weight=tensor(heads * 128, 128),
                    dt_bias=tensor(heads * 128),
                    a_log=tensor(heads),
                )
                tk, tv = tensor(length, heads, 128), tensor(length, heads, 128)
                beta = tensor(length, heads, 1).sigmoid()

                def invoke(k, v, b):
                    return self.call_dynamic(*args, text_k=k, text_v=v, text_beta=b, **opt)

                reference = invoke(tk, tv, beta)

                def padded(t):
                    return t.as_strided(t.shape, tuple(2**43 if n == 1 else d for n, d in zip(t.shape, t.stride())))

                for deterministic in (True, False):
                    with self.subTest(deterministic=deterministic):
                        torch.use_deterministic_algorithms(deterministic)
                        result = invoke(padded(tk), padded(tv), padded(beta))
                        self.assertTrue(torch.equal(result.cpu().view(torch.int16), reference.cpu().view(torch.int16)))

    @torch.inference_mode()
    def test_projected_inputs(self):
        for f, h, length in ((85, 7, 3797), (87, 14, 257), (85, 7, 405), (85, 7, 0)):
            with self.subTest(frames=f, heads=h, length=length):
                torch.use_deterministic_algorithms(True)
                args, kwargs, gold = projected_case(f, h, (27, 15), length, self.device, width=5376)
                output = self.call_dynamic(*args, **kwargs)
                check(output, gold)
                if (f, h, length) == (85, 7, 3797):
                    torch.use_deterministic_algorithms(False)
                    other = self.call_dynamic(*args, **kwargs)
                    check(other, gold)
                    self.assertTrue(torch.equal(output.cpu().view(torch.int16), other.cpu().view(torch.int16)))
