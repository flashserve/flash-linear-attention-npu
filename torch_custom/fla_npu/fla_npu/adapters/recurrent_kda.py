"""Use Ascend C Recurrent KDA behind the upstream ``fla.ops.kda`` recurrent API.

This adapter preserves the public contracts of ``fla.ops.kda.fused_recurrent_kda``
and ``fla.ops.kda.fused_recurrent.fused_recurrent_kda_fwd`` while routing all
computation exclusively through ``fla_npu.ops.ascendc.npu_recurrent_kda`` with no
Python or Triton computation fallback.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any, Callable, Dict, Optional, Tuple

_ORIGINALS: Dict[Tuple[str, str], Callable[..., Any]] = {}


def _load_npu_recurrent_kda():
    from fla_npu.ops.ascendc import npu_recurrent_kda

    return npu_recurrent_kda


def _tensor_byte_span(tensor) -> Optional[Tuple[int, int]]:
    if tensor is None or tensor.numel() == 0:
        return None
    elem_bytes = tensor.element_size()
    base = int(tensor.data_ptr())
    min_rel = 0
    max_rel = 0
    for dim, stride in zip(tensor.shape, tensor.stride()):
        span = (int(dim) - 1) * int(stride)
        if span < 0:
            min_rel += span
        else:
            max_rel += span
    return base + min_rel * elem_bytes, base + (max_rel + 1) * elem_bytes


def _tensors_overlap(lhs, rhs) -> bool:
    if lhs is None or rhs is None or lhs.device != rhs.device:
        return False
    lhs_span = _tensor_byte_span(lhs)
    rhs_span = _tensor_byte_span(rhs)
    if lhs_span is None or rhs_span is None:
        return False
    return lhs_span[0] < rhs_span[1] and rhs_span[0] < lhs_span[1]


def fused_recurrent_kda_fwd(
    q,
    k,
    v,
    g,
    beta,
    A_log=None,
    dt_bias=None,
    initial_state=None,
    scale: Optional[float] = None,
    output_final_state: bool = False,
    inplace_final_state: bool = True,
    state_v_first: bool = False,
    cu_seqlens=None,
    ssm_state_indices=None,
    num_accepted_tokens=None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: Optional[float] = None,
    out=None,
    **kwargs,
):
    """Drop-in Ascend C implementation for ``fla.ops.kda.fused_recurrent.fused_recurrent_kda_fwd``."""
    del kwargs
    import torch

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            "fused_recurrent_kda_fwd expects 4D BSND tensors q/k/v, got shapes "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}."
        )
    batch, _, _, key_dim = k.shape
    hv, value_dim = v.shape[2], v.shape[3]
    num_seqs = batch if cu_seqlens is None else int(cu_seqlens.shape[0]) - 1
    if scale is None:
        scale = float(key_dim) ** -0.5

    if out is None:
        out_buf = torch.zeros_like(v) if cu_seqlens is not None else None
    else:
        if tuple(out.shape) != tuple(v.shape):
            raise AssertionError(
                f"out shape {tuple(out.shape)} must match v shape {tuple(v.shape)}"
            )
        if initial_state is not None and _tensors_overlap(out, initial_state):
            raise RuntimeError(
                "fused_recurrent_kda_fwd: out buffer must not overlap initial_state."
            )
        out_buf = out

    if initial_state is None:
        if inplace_final_state:
            raise AssertionError("initial_state must not be None when inplace_final_state=True")
        state_shape = (num_seqs, hv, value_dim, key_dim) if state_v_first else (num_seqs, hv, key_dim, value_dim)
        init_state = torch.zeros(state_shape, dtype=torch.float32, device=q.device)
    elif not inplace_final_state and initial_state.dtype != torch.float32:
        # Upstream fused_recurrent_kda_fwd allocates FP32 final_state when non-inplace.
        # Lossless widening to FP32 before AscendC execution preserves caller's pool bit-for-bit
        # and avoids intermediate BF16 rounding on state writeback.
        init_state = initial_state.to(torch.float32)
    else:
        init_state = initial_state

    if A_log is not None and A_log.ndim == 0 and hv == 1:
        A_log = A_log.reshape(1)
    if isinstance(A_log, torch.Tensor) and A_log.dtype != torch.float32:
        A_log = A_log.float()
    if isinstance(dt_bias, torch.Tensor) and dt_bias.dtype != torch.float32:
        dt_bias = dt_bias.float()

    # Zero-sync empty-request early return: avoid device-to-host cu_seqlens[-1].item()
    # on hot paths; npu_recurrent_kda handles non-indexed empty cu_seqlens natively.
    empty_cu_cpu = (
        cu_seqlens is not None and cu_seqlens.device.type == "cpu"
        and int(cu_seqlens[-1].item()) == 0
    )
    empty_indexed = (
        ssm_state_indices is not None and (
            int(ssm_state_indices.numel()) == 0
            or (v.shape[1] == 1 and cu_seqlens is not None and int(cu_seqlens.numel()) == 2
                and int(cu_seqlens[-1].item()) == 0)
        )
    )
    if v.shape[1] == 0 or empty_cu_cpu or empty_indexed:
        attn_out = out_buf if out_buf is not None else torch.zeros_like(v)
        if inplace_final_state:
            final_state = initial_state
        elif output_final_state:
            final_state = init_state.clone()
        else:
            final_state = None
        return attn_out, final_state

    safe_gate = bool(use_gate_in_kernel and lower_bound is not None)
    npu_op = _load_npu_recurrent_kda()
    attn_out, final_state = npu_op(
        q,
        k,
        v,
        g,
        beta,
        init_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        A_log=A_log,
        dt_bias=dt_bias,
        num_accepted_tokens=num_accepted_tokens,
        layout="BSND",
        scale=scale,
        output_final_state=bool(output_final_state),
        inplace_final_state=bool(inplace_final_state),
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_gate_in_kernel=bool(use_gate_in_kernel),
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        state_v_first=bool(state_v_first),
        out=out_buf,
    )
    if inplace_final_state:
        final_state = initial_state
    elif not output_final_state:
        final_state = None
    return attn_out, final_state


def fused_recurrent_kda(
    q,
    k,
    v,
    g,
    beta,
    A_log=None,
    dt_bias=None,
    scale: Optional[float] = None,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: Optional[float] = None,
    state_v_first: bool = False,
    cu_seqlens=None,
    **kwargs,
):
    """Drop-in Ascend C implementation for ``fla.ops.kda.fused_recurrent_kda``."""
    if "transpose_state_layout" in kwargs:
        if state_v_first:
            raise ValueError(
                "Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`."
            )
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop("transpose_state_layout")

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
                "Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                "The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if scale is None:
        scale = float(k.shape[-1]) ** -0.5
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")

    return fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=False,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        state_v_first=state_v_first,
    )


def install_fla_recurrent_kda_adapter() -> bool:
    """Patch ``fla.ops.kda`` recurrent entrypoints to call Ascend C ``npu_recurrent_kda``."""
    if _ORIGINALS:
        return False

    _load_npu_recurrent_kda()
    targets = (
        ("fla.ops.kda.fused_recurrent", "fused_recurrent_kda_fwd", fused_recurrent_kda_fwd),
        ("fla.ops.kda.fused_recurrent", "fused_recurrent_kda", fused_recurrent_kda),
        ("fla.ops.kda", "fused_recurrent_kda", fused_recurrent_kda),
    )
    loaded = []
    for mod_name, attr_name, replacement in targets:
        module = importlib.import_module(mod_name)
        loaded.append((module, mod_name, attr_name, getattr(module, attr_name), replacement))
    for module, mod_name, attr_name, original, replacement in loaded:
        _ORIGINALS[(mod_name, attr_name)] = original
        setattr(module, attr_name, replacement)
    return True


def remove_fla_recurrent_kda_adapter() -> bool:
    """Restore the original ``fla.ops.kda`` recurrent entrypoints."""
    if not _ORIGINALS:
        return False
    for (mod_name, attr_name), original in tuple(_ORIGINALS.items()):
        module = importlib.import_module(mod_name)
        setattr(module, attr_name, original)
    _ORIGINALS.clear()
    return True


def is_fla_recurrent_kda_adapter_installed() -> bool:
    return bool(_ORIGINALS)
