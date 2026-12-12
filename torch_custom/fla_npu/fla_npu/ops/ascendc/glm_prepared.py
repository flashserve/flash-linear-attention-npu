"""Explicit immutable weight preparation for the ordinary GLM Verify operator."""

def prepare_glm_kda_weights(in_weight, out_weight):
    """Return independent BF16 Wi/Wo allocations in layout version 1.

    Call after loading or reloading weights, outside inference timing and graph
    capture. This function does not cache tensors or detect external mutations.
    The result must stay immutable and alive while a call or graph can read it;
    a reload requires new preparation and recapture of dependent graphs.
    CPU preparation followed by an explicit device transfer is also supported.
    Retaining the ND weights permits an explicit fallback to the original API.
    """
    import torch

    for name, value, shape in (
        ("in_weight", in_weight, (24896, 4096)),
        ("out_weight", out_weight, (4096, 8192)),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(name + " must be a Tensor")
        if value.dtype != torch.bfloat16:
            raise TypeError(name + " must be BF16")
        if tuple(value.shape) != shape:
            raise ValueError(name + " has an unsupported logical shape")
        if value.requires_grad:
            raise ValueError(name + " must not require gradients")
        if not value.is_contiguous():
            raise ValueError(name + " must be contiguous ND")
    if in_weight.device != out_weight.device:
        raise ValueError("Wi and Wo must be on the same device")

    def pack(value):
        n, k = value.shape
        packed = value.reshape(n // 16, 16, k // 16, 16).permute(2, 0, 1, 3).contiguous()
        if packed.device.type == "npu":
            import torch_npu

            # The four axes encode NZ explicitly; ACL receives plain ND storage.
            if torch_npu.get_npu_format(packed) != 2:
                packed = torch_npu.npu_format_cast(packed, 2)
        return packed

    return pack(in_weight), pack(out_weight)
