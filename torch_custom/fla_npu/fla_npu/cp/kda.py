"""Model-facing forward for continuous KDA context parallelism."""

import math
import struct
import sys
from typing import TYPE_CHECKING, NamedTuple

from .context import FlashKdaCpContext
from .session import KCP_FORWARD_MODES, _agree, _require_eager

if TYPE_CHECKING:
    from torch import Tensor


class FlashKdaCpFwdResult(NamedTuple):
    """Local attention output, optional end state and the paired backward caches."""

    out: "Tensor"
    final_state: "Tensor | None"
    H0: "Tensor | None"
    aqk: "Tensor | None"
    akk: "Tensor | None"
    gk: "Tensor | None"
    w: "Tensor | None"
    qg: "Tensor | None"
    kg: "Tensor | None"
    v_new: "Tensor | None"
    h: "Tensor | None"
    q_hat: "Tensor | None"
    k_hat: "Tensor | None"
    q_rstd: "Tensor | None"
    k_rstd: "Tensor | None"
    beta_eff: "Tensor | None"


def _agree_forward(group, options, error, *, batch_id=0, exchange_mode=0, save_policy=0, forward_agreement=None, relay_eligible=False):
    import torch
    import torch.distributed as dist

    if dist.get_backend(group) == "gloo":
        scale, save_final, heads, lower_bound = (0.0, False, 0, 0.0) if options is None else options[:4]
        # Match Python equality for the two signed zero representations.
        scale_bits, = struct.unpack("=q", struct.pack("=d", scale or 0.0))
        bound_bits, = struct.unpack("=q", struct.pack("=d", lower_bound))
        packet = [int(error is not None), scale_bits, int(save_final), heads, bound_bits,
                  batch_id, exchange_mode, save_policy, int(options[4]) if options and len(options) > 4 else 0]
        packet.append(int(relay_eligible))
        with torch.inference_mode(False):
            local = torch.tensor(packet, dtype=torch.int64, device="cpu")
            if forward_agreement is None:
                peers = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
                dist.all_gather(peers, local, group=group)
            else:
                agreement_group, ranks = forward_agreement
                peers = [torch.empty_like(local) for _ in ranks]
                operations = [dist.P2POp(dist.irecv, peer, rank, agreement_group)
                              for peer, rank in zip(peers, ranks)]
                operations.extend(dist.P2POp(dist.isend, local, rank, agreement_group) for rank in ranks)
                for request in dist.batch_isend_irecv(operations):
                    request.wait()
        reports = [peer.tolist() for peer in peers]
        if error is None and all(peer[:-1] == packet[:-1] for peer in reports):
            return relay_eligible and all(peer[-1] for peer in reports)
    # A mismatch is visible to every rank. Use the same collective to report
    # the original options and error strings before anyone launches the op.
    _agree(group, (batch_id, exchange_mode, save_policy, options), error)


def _gather_bnsd_inputs(layout, q, k, v, g, beta):
    import torch

    tensors = (q, k, v, g, beta)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("q, k, v, g and beta must be tensors")
    if layout in ("BNSD", "BSND"):
        if any(tensor.ndim != ndim or not tensor.is_contiguous()
               for tensor, ndim in zip(tensors, (4, 4, 4, 4, 3))):
            raise ValueError(f"{layout} requires contiguous rank-4 Q/K/V/g and rank-3 beta")
        return tensors if layout == "BNSD" else tuple(tensor.transpose(1, 2) for tensor in tensors)
    if layout not in ("TND", "NTD"):
        raise ValueError("layout must be BSND, BNSD, TND or NTD")
    if any(tensor.ndim != ndim for tensor, ndim in zip(tensors, (3, 3, 3, 3, 2))):
        raise ValueError("TND/NTD require rank-3 Q/K/V/g and rank-2 beta")
    if not g.is_contiguous() or not beta.is_contiguous():
        raise ValueError("TND/NTD require contiguous gate and beta")
    for tensor in (q, k, v):
        span = 1
        for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
            if stride <= 0 or (size > 1 and stride < span):
                raise ValueError("TND/NTD Q/K/V require positive strides and non-overlapping axes")
            span += (size - 1) * stride
    if layout == "TND":
        tensors = tuple(tensor.transpose(0, 1) for tensor in tensors)
    return tuple(tensor.unsqueeze(0) for tensor in tensors)


def flash_kda_cp(q, k, v, g, beta, *, cp_context, A_log=None, dt_bias=None,
                 initial_state=None, scale=None, layout="BSND", use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                 use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, lower_bound=None,
                 output_final_state=False, return_intermediate_states=False,
                 disable_recompute=False, state_v_first=False, safe_gate=False) -> FlashKdaCpFwdResult:
    """Run the explicit SHMEM forward and return its fixed set of named outputs."""
    import torch

    if not isinstance(cp_context, FlashKdaCpContext):
        raise TypeError("cp_context must come from build_flash_kda_cp_context")
    session = cp_context.session
    shmem = session._shmem
    if shmem.handle is None:
        raise ValueError("FlashKdaCpSession is closed")

    error = None
    save_policy = 0
    with torch.npu.device(shmem.device):
        try:
            _require_eager(torch.npu)
            flags = (use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
                     allow_neg_eigval, output_final_state, return_intermediate_states, disable_recompute, state_v_first,
                     safe_gate)
            if any(type(flag) is not bool for flag in flags):
                raise ValueError("flash_kda_cp activation and output flags must be bool")
            if initial_state is not None or allow_neg_eigval:
                raise NotImplementedError("flash_kda_cp requires zero initial state and allow_neg_eigval=False")
            if not use_gate_in_kernel:
                A_log, dt_bias, lower_bound = None, None, 0.0
            elif lower_bound is None:
                if safe_gate:
                    raise ValueError("lower_bound is required when safe_gate and use_gate_in_kernel are True")
                if A_log is None:
                    raise ValueError("A_log is required for the raw Softplus gate")
                lower_bound = 0.0
            elif (type(lower_bound) not in (float, int) or not -5 <= lower_bound < 0 or
                  struct.unpack("=f", struct.pack("=f", lower_bound))[0] == 0.0):
                raise ValueError("lower_bound must be in [-5, 0) and remain negative in FP32")
            if shmem.stream != torch.npu.current_stream(shmem.device):
                raise ValueError("flash_kda_cp requires the SHMEM session's creation stream")
            raw_inputs = (q, k, v, g, beta)
            q, k, v, g, beta = _gather_bnsd_inputs(layout, *raw_inputs)
            heads = q.shape[1]
            if not 1 <= heads <= session.num_heads:
                raise ValueError("value heads exceed the SHMEM session capacity")
            tensors, scale = _prepare_inputs(
                shmem.device, heads, cp_context.metadata.num_tokens,
                q, k, v, g, beta, A_log, dt_bias, scale, output_final_state,
                allow_strided_inputs=True,
            )
            needs_backward = (not torch.is_inference_mode_enabled() and torch.is_grad_enabled() and
                              any(tensor is not None and tensor.requires_grad
                                  for tensor in (*raw_inputs, A_log, dt_bias)))
            if needs_backward:
                if shmem.exchange_mode == KCP_FORWARD_MODES["ptp_scan_em"]:
                    raise NotImplementedError("KCP training caches require a SHMEM AllGather session")
                if not shmem.supports_training_caches:
                    raise NotImplementedError("KCP training caches currently require Ascend 950")
                save_policy = 2 if disable_recompute else 1
            struct.pack("=f", scale)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            error = exc if isinstance(exc, NotImplementedError) else str(exc)
        forward_flags = (int(state_v_first is True) | (int(return_intermediate_states is True) << 1) |
                         (int(safe_gate is True) << 2) | (int(use_gate_in_kernel is True) << 3) |
                         (int(A_log is not None) << 4) | (int(dt_bias is not None) << 5) |
                         (int(use_qk_l2norm_in_kernel is True) << 6) |
                         (int(use_beta_sigmoid_in_kernel is True) << 7))
        options = None if error is not None else (float(scale), output_final_state, heads, float(lower_bound),
                                                  forward_flags)
        packed_tnd = (layout == "TND" and shmem.relay_layout in (6, 10) and len(shmem.devices) == 4 and
                      error is None and heads in (32, 96))
        relay_eligible = (error is None and shmem.relay_layout != 0 and
                          ((layout == "BNSD" and (shmem.relay_layout < 5 or len(shmem.devices) == 6)) or packed_tnd) and
                          heads in (32, 96) and q.shape[0] == 1 and q.shape[-1] == 128 and
                          all(t.dtype == torch.bfloat16 for t in (q, k, v)) and
                          g.dtype == beta.dtype == torch.float32 and save_policy == 0 and
                          not state_v_first and safe_gate and lower_bound == -5.0 and
                          use_gate_in_kernel and use_beta_sigmoid_in_kernel and use_qk_l2norm_in_kernel)
        relay_enabled = _agree_forward(shmem.group, options, error, batch_id=cp_context.batch_id,
                       exchange_mode=cp_context.exchange_mode, save_policy=save_policy,
                       forward_agreement=shmem.forward_agreement, relay_eligible=relay_eligible)
        alpha, bias = tensors[-2:]
        bias = None if bias is None else bias.reshape(heads, 128)
        inputs = tuple(tensor.detach() for tensor in raw_inputs)
        result = shmem.forward(
            *inputs, alpha, bias, output_final_state, cp_context,
            scale=float(scale), lower_bound=float(lower_bound), relay_enabled=relay_enabled,
            layout={"BNSD": 0, "BSND": 1, "TND": 2, "NTD": 3}[layout],
            save_training=save_policy != 0, disable_recompute=save_policy == 2, state_v_first=state_v_first,
            return_intermediate_states=return_intermediate_states, safe_gate=safe_gate,
            use_gate_in_kernel=use_gate_in_kernel, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        )
        return FlashKdaCpFwdResult(*result)


def _prepare_inputs(device, heads, tokens, q, k, v, g, beta, A_log, dt_bias, scale, output_final_state, *,
                    allow_strided_inputs=False):
    import torch

    inputs = (q, k, v, g, beta)
    if (any(not isinstance(value, torch.Tensor) for value in inputs) or
            any(value is not None and not isinstance(value, torch.Tensor) for value in (A_log, dt_bias))):
        raise TypeError("q, k, v, g, beta must be tensors and A_log/dt_bias must be tensors or None")
    if q.shape != (1, heads, tokens, 128) or str(q.device) != str(device):
        raise ValueError("q shape and device must match the CP batch")
    q, k, v, g, beta = (value.detach() for value in inputs)
    A_log = None if A_log is None else A_log.detach()
    dt_bias = None if dt_bias is None else dt_bias.detach()
    default_scale = 128 ** -0.5
    scale = default_scale if scale is None else scale
    _, errors = _forward_input_signature(
        q, k, v, g, beta, A_log, dt_bias, scale, output_final_state, allow_bf16_gate=True,
        allow_strided_inputs=allow_strided_inputs,
    )
    if errors:
        raise ValueError("flash_kda_cp: " + "; ".join(errors))
    return (q, k, v, g, beta, A_log, dt_bias), scale


def _forward_input_signature(q, k, v, g, beta, a_log, bias, scale, final, *,
                             allow_bf16_gate=False, allow_strided_inputs=False):
    import torch
    errors = []
    shapes = [tuple(x.shape) for x in (q, k, v, g)]
    if q.ndim != 4 or any(s != shapes[0] for s in shapes):
        errors.append("q/k/v/g must have equal BNSD shapes")
    elif q.shape[0] != 1 or q.shape[-1] != 128 or min(q.shape[1:3]) < 1:
        errors.append("expected B=1, H,T>0, K=V=128")
    if tuple(beta.shape) != tuple(q.shape[:-1]):
        errors.append("beta must be BNS")
    heads = q.shape[1] if q.ndim == 4 else 0
    if a_log is not None and tuple(a_log.shape) != (heads,):
        errors.append("A_log must be [H]")
    if bias is not None and tuple(bias.shape) not in ((heads, 128), (heads * 128,)):
        errors.append("dt_bias must be [H,128] or [H*128]")
    for name, tensor in zip(("q", "k", "v", "g", "beta", "A_log"),
                            (q, k, v, g, beta, a_log)):
        if tensor is None:
            continue
        dtype = torch.bfloat16 if name in ("q", "k", "v") else torch.float32
        if tensor.dtype != dtype and not (allow_bf16_gate and name in ("g", "beta") and tensor.dtype == torch.bfloat16):
            errors.append(f"{name} has unsupported dtype")
    tensors = (q, k, v, g, beta) + tuple(x for x in (a_log, bias) if x is not None)
    if any(x.device != q.device for x in tensors) or q.device.type not in ("npu", "privateuseone"):
        errors.append("all tensors must be on the same NPU")
    if any(not x.is_contiguous() for x in tensors[5 if allow_strided_inputs else 0:]):
        errors.append("all inputs must be contiguous")
    formats = None
    if q.device.type in ("npu", "privateuseone"):
        runtime = sys.modules.get("torch_npu")
        if runtime is None:
            errors.append("initialize the torch_npu runtime before KDA CP")
        else:
            try:
                formats = tuple(int(runtime.get_npu_format(x)) for x in tensors)
                if any(value not in (0, 2, 30, 47) for value in formats):
                    errors.append(f"all inputs must use public NPU formats, got {formats}")
            except Exception as exc:
                errors.append(f"cannot inspect physical NPU formats: {exc}")
    if bias is not None and bias.dtype != torch.float32:
        errors.append("dt_bias must be FP32")
    if any(x.requires_grad for x in tensors):
        errors.append("explicit-forward API requires detached inputs; use saved cache for explicit backward")
    if not isinstance(scale, (float, int)) or not math.isfinite(scale):
        errors.append("scale must be finite")
    if type(final) is not bool:
        errors.append("output_final_state must be bool")
    signature = (tuple(shapes), tuple(beta.shape), str(q.dtype), str(g.dtype),
                 str(beta.dtype), None if a_log is None else tuple(a_log.shape), None if bias is None else tuple(bias.shape),
                 float(scale) if isinstance(scale, (float, int)) else repr(scale), final, formats)
    return signature, errors
