# SPDX-License-Identifier: BSD-3-Clause
"""VDN from per-frame means and projected text inputs (inference, FP32 Newton)."""

import torch

from ..ascendc import npu_vdn_forward


def _fits_text_layout(tensor, *, key_or_value):
    """The device indexes this view with signed 32-bit element offsets."""
    shape, strides = tensor.shape, tensor.stride()
    active = [(size, stride) for size, stride in zip(shape, strides) if size > 1]
    if any(stride <= 0 for _, stride in active):
        return False
    if 1 + sum((size - 1) * stride for size, stride in active) > 2**31 - 1:
        return False
    if key_or_value:
        length, heads, dim = shape
        row_span = (heads - 1) * strides[1] + dim
        return strides[2] == 1 and (heads == 1 or strides[1] >= dim) and (length == 1 or strides[0] >= row_span)
    return True


def _matches(tensor, device, dtype, shape):
    return (
        tensor.device == device
        and tensor.dtype == dtype
        and tensor.shape == shape
        and tensor.is_contiguous()
        and tensor.data_ptr() % 32 == 0
        and not tensor.is_neg()
        and not tensor.is_conj()
    )


def _validate_video(q, k, v, beta, bounds, short_conv, frame_size):
    frames, heads, tokens, dim = q.shape
    device, bf = q.device, torch.bfloat16
    if not all(
        x.ndim == 4 and _matches(x.transpose(1, 2), device, bf, (frames, tokens, heads, dim)) for x in (q, k, v)
    ):
        raise ValueError("Q/K/V must be aligned BF16 views of contiguous [F,S,H,128] on the video device")
    if not _matches(beta, device, bf, (frames, heads, tokens)):
        raise ValueError("beta must be aligned contiguous BF16 [F,H,S] on the video device")
    if bounds.shape != (frames, 2) or bounds.device.type != "cpu" or bounds.dtype != torch.int64:
        raise ValueError("bounds must be CPU int64 [F,2]")

    weights = short_conv or {}
    if frame_size is not None:
        grid = tuple(frame_size)
        if len(grid) != 2 or any(type(axis) is not int or axis < 1 for axis in grid) or grid[0] * grid[1] != tokens:
            raise ValueError("frame_size must be a positive (height, width) pair with height*width=S")
    if weights:
        if set(weights) != {"k", "v"} or frame_size is None:
            raise ValueError("short_conv requires K and V weights and frame_size=(height, width)")
        for pair in weights.values():
            if (
                len(pair) != 2
                or not _matches(pair[0], device, bf, (heads * dim, 1, 5, 5))
                or not _matches(pair[1], device, bf, (heads * dim, 5))
            ):
                raise ValueError("short_conv requires aligned contiguous BF16 [H*128,1,5,5] and [H*128,5] weights")
    else:
        grid = (1, tokens)

    if not all(0 <= lo <= i <= hi < frames for i, (lo, hi) in enumerate(bounds.tolist())):
        raise ValueError("bounds must satisfy 0 <= lo <= frame <= hi < F")
    return grid, weights


def _validate_projection(q, frame_mean, down_weight, up_weight, dt_bias, a_log):
    f, h, _, d = q.shape
    if (
        frame_mean.ndim != 2
        or frame_mean.shape[0] != f
        or not 1 <= frame_mean.shape[1] <= 65536
        or down_weight.shape != (128, frame_mean.shape[1])
        or up_weight.shape != (h * d, 128)
        or dt_bias.numel() != h * d
        or a_log.shape != (h,)
    ):
        raise ValueError(
            "expected frame_mean [F,W], down [128,W], up [H*128,128], H*128 biases and a_log [H], with 1 <= W <= 65536"
        )
    inputs = (frame_mean, down_weight, up_weight, dt_bias, a_log)
    if any(t.device != q.device or t.dtype not in (torch.float32, torch.bfloat16) for t in inputs):
        raise ValueError("alpha inputs must be FP32 or BF16 on the video device")
    return inputs


def _validate_text(q, text_k, text_v, text_beta):
    _, h, _, d = q.shape
    text = (text_k, text_v, text_beta)
    if any(t is not None for t in text):
        if any(t is None or t.dtype != torch.bfloat16 or t.device != q.device for t in text):
            raise ValueError("text K, V and beta must be supplied together in BF16 on the video device")
        if (
            text_k.ndim != 3
            or text_k.shape[1:] != (h, d)
            or text_v.shape != text_k.shape
            or text_beta.shape not in ((text_k.shape[0], h), (text_k.shape[0], h, 1))
        ):
            raise ValueError("text input shapes must be [L,H,128], [L,H,128] and [L,H] or [L,H,1]")
    length = 0 if text_k is None else text_k.shape[0]
    if length > 65536:
        raise ValueError("VDN text length must be <= 65536")
    return length


def vdn_forward_from_features(
    q,
    k,
    v,
    beta,
    bounds,
    *,
    frame_mean,
    down_weight,
    up_weight,
    dt_bias,
    a_log,
    text_k=None,
    text_v=None,
    text_beta=None,
    short_conv=None,
    frame_size=None,
    frame_tile=None,
    value_first=False,
):
    """Compute the out-of-window VDN readout in one mixed AIC/AIV kernel on 910B or 910C.

    F is the frame count (1 to 1024), H the local head count (1 to 64),
    S the positive token count per frame, and W the frame-mean width
    (1 to 65536). The head dimension is 128. Panel indexing and available
    device memory constrain S. The projected text length L (0 to 65536)
    is independent of F * S.

    Pass q, k and v as BF16 [F,H,S,128] views obtained by transposing
    axes 1 and 2 of contiguous [F,S,H,128] tensors. beta is contiguous
    BF16 [F,H,S]. Each row of CPU int64 bounds [F,2] gives an inclusive
    window [lo, hi] containing the current frame. All other tensors must
    be on the same NPU.

    The keyword-only inputs frame_mean [F,W], down_weight [128,W],
    up_weight [H*128,128], dt_bias (H*128 elements) and a_log [H] are
    contiguous FP32 or BF16 tensors used to compute frame decay.

    Supply text_k and text_v in BF16 [L,H,128] with post-sigmoid BF16
    text_beta [L,H] or [L,H,1]. Omit all three or pass L=0 for zero
    initial state. To enable short convolution, provide frame_size as
    (height, width) with height * width == S and short_conv as a mapping
    from both "k" and "v" to pairs of BF16 spatial [H*128,1,5,5] and
    temporal [H*128,5] weights.

    frame_tile optionally caps frames per panel at a positive power of
    two. Actual panels may be smaller. value_first has no effect.
    Use inference_mode or no_grad with matmul and convolution HF32 off.
    Both PyTorch determinism settings use the same kernel.

    Returns a BF16 tensor of shape [F,H,S,128].
    """
    if torch.is_grad_enabled():
        raise ValueError("vdn_forward_from_features requires an inference or no_grad context")
    if q.ndim != 4 or q.device.type != "npu" or q.dtype != torch.bfloat16:
        raise ValueError("VDN requires BF16 NPU video Q/K/V with shape [F,H,S,128]")
    f, h, s, d = q.shape
    if not (1 <= f <= 1024 and 1 <= h <= 64 and s > 0 and d == 128):
        raise ValueError("VDN requires 1 <= F <= 1024, 1 <= H <= 64, positive S and D=128")
    inputs = _validate_projection(q, frame_mean, down_weight, up_weight, dt_bias, a_log)
    if frame_tile is not None and (type(frame_tile) is not int or frame_tile < 1 or frame_tile & (frame_tile - 1)):
        raise ValueError("frame_tile must be a positive power of two")

    length = _validate_text(q, text_k, text_v, text_beta)
    grid, weights = _validate_video(q, k, v, beta, bounds, short_conv, frame_size)
    if not torch.npu.get_device_name(q.device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        raise RuntimeError("VDN requires an Ascend 910B or 910C device")
    if torch.npu.matmul.allow_hf32 or torch.npu.conv.allow_hf32:
        raise ValueError("the FP32 VDN frontend requires HF32 disabled")

    with torch.npu.device(q.device), torch.autocast(device_type=q.device.type, enabled=False):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("VDN does not support stream capture")
        if length:
            tk, tv = text_k, text_v
            tb = (text_beta.squeeze(-1) if text_beta.ndim == 3 else text_beta).transpose(0, 1)
            if any(
                t.data_ptr() % 32 or not _fits_text_layout(t, key_or_value=True) for t in (tk, tv)
            ) or not _fits_text_layout(tb, key_or_value=False):
                raise ValueError("text K/V require aligned rows and all text strides must fit signed 32-bit offsets")
        else:
            tk = tv = tb = None
        if not all(t.is_contiguous() for t in inputs) or any(
            t.data_ptr() % 32 for t in (frame_mean, down_weight, up_weight, dt_bias)
        ):
            raise ValueError("alpha operands must be contiguous, with 32-byte aligned mean, weights and bias")

        k_spatial, k_temporal = weights.get("k", (None, None))
        v_spatial, v_temporal = weights.get("v", (None, None))
        return npu_vdn_forward(
            q, k, v, beta, bounds.contiguous().to(q.device),
            frame_mean, down_weight, up_weight, dt_bias.view(-1), a_log,
            tk, tv, tb, k_spatial, k_temporal, v_spatial, v_temporal,
            grid_h=grid[0], grid_w=grid[1], frame_tile=min(frame_tile or 0, 1024),
        )
