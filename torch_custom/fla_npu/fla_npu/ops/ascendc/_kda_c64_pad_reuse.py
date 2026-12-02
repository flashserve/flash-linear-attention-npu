"""Small-KV padding route through the public KDA V2 forward call.

Only the measured preactivated-gate scenario is selected automatically. Other
inputs retain the original public entry and its existing validation.
"""

import math

import torch

KEY_OUTPUTS = frozenset((2, 5, 7, 8))  # gk, w, qg, kg
VALUE_OUTPUTS = frozenset((6, 9))      # u, v_new


def eligible(q, k, v, g, beta, scale, *, chunk_size=64, layout="BSND",
             initial_state=None, output_final_state=False,
             cu_seqlens=None, chunk_indices=None,
             safe_gate=False, lower_bound=None,
             use_gate_in_kernel=False, A_log=None,
             dt_bias=None, disable_recompute=False,
             return_intermediate_states=False, state_v_first=False,
             epsilon=1e-6, use_qk_l2norm_in_kernel=False,
             use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
             use_exp2=True, q_hat_out=None, k_hat_out=None,
             q_rstd_out=None, k_rstd_out=None, beta_eff_out=None):
    """Conservative policy; False delegates to the unmodified public call."""
    if not all(isinstance(x, torch.Tensor) for x in (q, k, v, g, beta)):
        return False
    if q.device.type != "npu":
        return False
    device_name = str(torch.npu.get_device_name(q.device))
    if not any(tag in device_name for tag in ("Ascend910B", "Ascend910C", "Ascend910_93")):
        return False
    if (chunk_size != 64 or layout not in ("BSND", "TND") or
            not output_final_state or initial_state is None or
            safe_gate or use_gate_in_kernel or A_log is not None or
            dt_bias is not None or state_v_first or
            return_intermediate_states or not use_qk_l2norm_in_kernel or
            use_beta_sigmoid_in_kernel or allow_neg_eigval or use_exp2 is not False):
        return False
    if (not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or
            epsilon is None or not math.isfinite(float(epsilon)) or
            float(epsilon) <= 0):
        return False
    if (q.dtype not in (torch.bfloat16, torch.float16, torch.float32) or
            k.dtype != q.dtype or v.dtype != q.dtype or
            g.dtype != torch.float32 or beta.dtype != torch.float32):
        return False
    if any(x.device != q.device or not x.is_contiguous() for x in (q, k, v, g, beta)):
        return False
    rank = 3 if layout == "TND" else 4
    if (q.ndim != rank or k.shape != q.shape or g.shape != q.shape or
            v.shape[:-1] != q.shape[:-1] or beta.shape != q.shape[:-1]):
        return False
    if any(int(size) <= 0 for size in q.shape):
        return False
    kd, vd = int(q.shape[-1]), int(v.shape[-1])
    if (kd, vd) not in ((60, 60), (100, 100)):
        return False
    heads = int(q.shape[1] if rank == 3 else q.shape[2])
    if initial_state is not None:
        if (not isinstance(initial_state, torch.Tensor) or
                initial_state.dtype != torch.float32 or
                initial_state.device != q.device or
                not initial_state.is_contiguous() or
                initial_state.shape[-3:] != (heads, kd, vd)):
            return False
    if chunk_indices is not None:
        return False
    if rank == 3:
        if not isinstance(cu_seqlens, (list, tuple)):
            return False
        try:
            cu = [int(x) for x in cu_seqlens]
        except (TypeError, ValueError):
            return False
        if (len(cu) < 2 or cu[0] != 0 or cu[-1] != q.shape[0] or
                any(a >= b for a, b in zip(cu, cu[1:]))):
            return False
        sequences = len(cu) - 1
    else:
        if cu_seqlens is not None:
            return False
        sequences = int(q.shape[0])
    if initial_state is not None and initial_state.shape != (sequences, heads, kd, vd):
        return False
    if rank == 3:
        head_shape = (heads, q.shape[0])
    else:
        head_shape = (q.shape[0], heads, q.shape[1])
    slots = (q_hat_out, k_hat_out, q_rstd_out, k_rstd_out, beta_eff_out)
    for index, slot in enumerate(slots):
        if slot is None:
            continue
        if (not isinstance(slot, torch.Tensor) or slot.device != q.device or
                not slot.is_contiguous() or slot.dtype != torch.float32):
            return False
        want = (*head_shape, kd) if index < 2 else head_shape
        if slot.shape != want:
            return False
    return True


def forward(native_fn, q, k, v, g, beta, scale, chunk_size=64, *, layout="BSND",
            initial_state=None, output_final_state=False, cu_seqlens=None,
            chunk_indices=None, safe_gate=False, lower_bound=None,
            use_gate_in_kernel=False, A_log=None, dt_bias=None,
            disable_recompute=False, return_intermediate_states=False,
            state_v_first=False, epsilon=1e-6,
            use_qk_l2norm_in_kernel=False,
            use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
            use_exp2=True, q_hat_out=None, k_hat_out=None,
            q_rstd_out=None, k_rstd_out=None, beta_eff_out=None,
            force_native=False):
    """Return the public tuple with logical shapes and caller-owned slots."""
    options = dict(
        layout=layout, initial_state=initial_state,
        output_final_state=output_final_state, cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices, safe_gate=safe_gate,
        lower_bound=lower_bound, use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log, dt_bias=dt_bias,
        disable_recompute=disable_recompute,
        return_intermediate_states=return_intermediate_states,
        state_v_first=state_v_first, epsilon=epsilon,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval, use_exp2=use_exp2,
        q_hat_out=q_hat_out, k_hat_out=k_hat_out,
        q_rstd_out=q_rstd_out, k_rstd_out=k_rstd_out,
        beta_eff_out=beta_eff_out)
    if force_native or not eligible(q, k, v, g, beta, scale, chunk_size=chunk_size, **options):
        return native_fn(q, k, v, g, beta, scale, chunk_size, **options)

    kd, vd = int(q.shape[-1]), int(v.shape[-1])
    physical = 64 if kd == 60 else 128
    promote = kd == 100 and q.dtype == torch.bfloat16
    q0, k0, v0 = ((x.float() for x in (q, k, v)) if promote else (q, k, v))
    def zero_extend_last(t):
        padded = torch.zeros((*t.shape[:-1], physical),
                             dtype=t.dtype, device=t.device)
        padded[..., :t.shape[-1]].copy_(t)
        return padded

    q0 = zero_extend_last(q0)
    k0 = zero_extend_last(k0)
    v0 = zero_extend_last(v0)
    g0 = zero_extend_last(g)
    if initial_state is not None:
        h0 = torch.zeros((*initial_state.shape[:-2], physical, physical),
                         dtype=initial_state.dtype, device=initial_state.device)
        h0[..., :kd, :vd].copy_(initial_state)
    else:
        h0 = None

    qhat_physical = (torch.empty((*q_hat_out.shape[:-1], physical),
                                 dtype=q_hat_out.dtype, device=q_hat_out.device)
                     if q_hat_out is not None else None)
    khat_physical = (torch.empty((*k_hat_out.shape[:-1], physical),
                                 dtype=k_hat_out.dtype, device=k_hat_out.device)
                     if k_hat_out is not None else None)
    physical_options = dict(options)
    physical_options.update(initial_state=h0, q_hat_out=qhat_physical,
                            k_hat_out=khat_physical)
    result = list(native_fn(
        q0, k0, v0, g0, beta, float(scale), chunk_size, **physical_options))

    def crop(t, *limits):
        if t is None:
            return None
        dims = tuple(slice(0, n) for n in limits)
        return t[(..., *dims)].contiguous()

    result[0] = crop(result[0], vd)
    if promote:
        result[0] = result[0].to(q.dtype)
    result[1] = crop(result[1], kd, vd)
    for index in KEY_OUTPUTS:
        result[index] = crop(result[index], kd)
    for index in VALUE_OUTPUTS:
        result[index] = crop(result[index], vd)
    result[10] = crop(result[10], kd, vd)
    if q_hat_out is not None:
        q_hat_out.copy_(qhat_physical[..., :kd])
    if k_hat_out is not None:
        k_hat_out.copy_(khat_physical[..., :kd])
    result[-1] = initial_state  # preserve public caller-owned tail slot
    return tuple(result)
