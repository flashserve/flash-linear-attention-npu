"""Representative shape-dynamic CATLASS TLA operator for Ascend 950."""

import torch

from .runtime import executors, launch_flat, require_tla


def _compile(tla, dtype):
    from catlass.tla.runtime import make_fake_tensor
    from .kernels.tla_add import add_kernel

    scalar_type = tla.Float32 if dtype == torch.float32 else tla.Float16
    # SIMT captures linear GM pointers. The runtime scalar supplies the
    # logical extent, so the same compiled ABI handles every input length.
    sample = make_fake_tensor(scalar_type, (1,), (1,), layout_tag=tla.arch.RowMajor)
    return tla.compile(
        add_kernel, sample, sample, sample, tla.Int32(1), tla.Int32(1),
        options="--npu-arch 3510",
    )


def _forward(x, y):
    if x.device.type != "npu" or y.device != x.device:
        raise ValueError("tla_add requires inputs on the same Ascend 950 NPU")
    if x.dtype not in (torch.float16, torch.float32) or y.dtype != x.dtype:
        raise TypeError("tla_add requires matching float16 or float32 input dtypes")
    if x.shape != y.shape or not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("tla_add requires contiguous inputs of the same shape")
    import torch_npu

    with torch.npu.device(x.device):
        props = torch.npu.get_device_properties(x.device)
        if "950" not in props.name:
            raise ValueError(f"tla_add requires Ascend 950, got {props.name}")
        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (x, y)):
            raise ValueError("tla_add requires dense ND or NCHW input storage")
        out = torch.empty_like(x)
        count = x.numel()
        if count:
            tla = require_tla()
            key = ("tla_add", "3510", x.device.index, x.dtype)
            executor = executors.get_or_compile(key, lambda: _compile(tla, x.dtype))
            # Leave room for the final grid-stride increment in the signed
            # 32-bit SIMT induction variable, including for very large inputs.
            max_elements = 1 << 30
            flat = (x.view(-1), y.view(-1), out.view(-1))
            for offset in range(0, count, max_elements):
                length = min(count - offset, max_elements)
                buffers = tuple(t.narrow(0, offset, length) for t in flat)
                blocks = min(props.vector_core_num, (length + 255) // 256)
                launch_flat(executor, buffers, (tla.Int32(length), tla.Int32(blocks)), blocks=blocks)
        return out


class _Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        return _forward(x, y)

    @staticmethod
    def backward(ctx, grad):
        return grad, grad


def tla_add(x, y):
    """Add two same-shape contiguous float16 or float32 NPU tensors."""
    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad):
        return _Add.apply(x, y)
    return _forward(x, y)
