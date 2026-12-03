"""Session, batch context and model entry point for continuous KDA context parallelism."""

from dataclasses import dataclass
import math
import os
import struct
import sys
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakKeyDictionary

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


class FlashKdaCpBwdResult(NamedTuple):
    """Local input gradients and this rank's contributions to gate parameters."""

    dq: "Tensor"
    dk: "Tensor"
    dv: "Tensor"
    dg: "Tensor"
    dbeta: "Tensor"
    dA_log: "Tensor"
    ddt_bias: "Tensor | None"


_companion_groups = WeakKeyDictionary()


def _control_group(cp_group):
    import torch.distributed as dist

    members = dist.get_process_group_ranks(cp_group)
    for group in (cp_group, dist.group.WORLD):
        if dist.get_backend(group) == "gloo" and dist.get_process_group_ranks(group) == members:
            return group
    if members != sorted(members):
        raise ValueError("KDA CP needs a pre-created Gloo group in CP rank order")
    if cp_group not in _companion_groups:
        _companion_groups[cp_group] = dist.new_group(
            ranks=members, backend="gloo", use_local_synchronization=True,
        )
    return _companion_groups[cp_group]


def _check_kcp_symbols(*symbols):
    from pathlib import Path
    from . import _stable
    from ..._op_abi import elf_exported_symbols

    context = _stable._layer_context()
    paths = (context["libraries"] if context else
             (os.environ.get("FLA_NPU_OP_API_LIBS") or os.environ.get("FLA_NPU_OP_API_LIB", "")).split(os.pathsep))
    exports = set()
    for path in paths:
        if path:
            exports.update(elf_exported_symbols(Path(path)))
    missing = {symbol + suffix for symbol in symbols for suffix in ("", "GetWorkspaceSize")} - exports
    if missing:
        raise RuntimeError("install a matching wheel containing KDA CP dependencies: " + ", ".join(sorted(missing)))


def _agree(group, signature, error=None):
    import torch
    import torch.distributed as dist

    reports = [None] * dist.get_world_size(group)
    with torch.inference_mode(False):
        dist.all_gather_object(reports, (signature, error), group=group)
    errors = [f"rank {i}: {failure}" for i, (_, failure) in enumerate(reports) if failure is not None]
    if any(value != reports[0][0] for value, _ in reports):
        errors.append("CP ranks disagree on plan metadata or forward options")
    if errors:
        exception = NotImplementedError if any(isinstance(failure, NotImplementedError) for _, failure in reports) else ValueError
        raise exception("Flash KDA CP preflight failed: " + "; ".join(errors))


def _agree_forward(group, options, error, *, batch_id=0, exchange_mode=0, save_policy=0):
    import torch
    import torch.distributed as dist

    if dist.get_backend(group) == "gloo":
        scale, save_final, heads, lower_bound = (0.0, False, 0, 0.0) if options is None else options
        # Match Python equality for the two signed zero representations.
        scale_bits, = struct.unpack("=q", struct.pack("=d", scale or 0.0))
        bound_bits, = struct.unpack("=q", struct.pack("=d", lower_bound))
        packet = [int(error is not None), scale_bits, int(save_final), heads, bound_bits,
                  batch_id, exchange_mode, save_policy]
        with torch.inference_mode(False):
            local = torch.tensor(packet, dtype=torch.int64, device="cpu")
            peers = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
            dist.all_gather(peers, local, group=group)
        if error is None and all(peer.tolist() == packet for peer in peers):
            return
    # A mismatch is visible to every rank. Use the same collective to report
    # the original options and error strings before anyone launches the op.
    _agree(group, (batch_id, exchange_mode, save_policy, options), error)


def _require_eager(npu):
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    if is_capturing is not None and is_capturing():
        raise NotImplementedError("flash_kda_cp does not support NPU graph capture")


@dataclass(frozen=True)
class FlashKdaCpContext:
    """Packed boundaries and dependencies for one CP batch."""

    session: "FlashKdaCpSession"
    metadata: object
    local_cu_seqlens: object
    pre_num_ranks_by_part: object
    post_num_ranks_by_part: object
    partition_layout: int = 0
    front_num_seqs: int = 0
    exchange_mode: int = 0
    batch_id: int = 0

    @property
    def cu_seqlens(self):
        return self.metadata.cu_seqlens


def _context_cpu_boundaries(cu_seqlens, cu_seqlens_cpu):
    import torch

    from ._kcp_cp_metadata import global_boundary_offsets

    primary_is_tensor = isinstance(cu_seqlens, torch.Tensor)
    if primary_is_tensor and (cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64)):
        raise ValueError("cu_seqlens must be a one-dimensional INT32 or INT64 tensor")
    on_device = primary_is_tensor and cu_seqlens.device.type != "cpu"
    if cu_seqlens_cpu is None:
        return cu_seqlens.cpu() if on_device else cu_seqlens
    if isinstance(cu_seqlens_cpu, torch.Tensor) and (
        cu_seqlens_cpu.device.type != "cpu" or cu_seqlens_cpu.ndim != 1
        or cu_seqlens_cpu.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens_cpu must be a one-dimensional CPU INT32 or INT64 tensor")
    mirror = global_boundary_offsets(cu_seqlens_cpu)
    if on_device:
        if len(mirror) != cu_seqlens.numel():
            raise ValueError("cu_seqlens_cpu must have the same length as cu_seqlens")
        return mirror
    primary = global_boundary_offsets(cu_seqlens)
    if primary != mirror:
        raise ValueError("cu_seqlens_cpu must match CPU cu_seqlens")
    return primary


class FlashKdaCpSession:
    """Own a SHMEM session across batches on the creation stream."""

    def __init__(self, shmem, rank, world_size, num_heads):
        self._shmem = shmem
        self.rank = rank
        self.world_size = world_size
        self.num_heads = num_heads
        self._batch_id = 0

    def _bind_batch(self, cu_seqlens, partition_layout, *, cu_seqlens_cpu=None):
        """Bind this batch without rebuilding the communication window."""
        import torch

        from ._kcp_cp_metadata import build_contiguous_metadata

        state = self._shmem
        if state.handle is None:
            raise RuntimeError("FlashKdaCpSession is closed")
        metadata = local = pre = post = error = None
        try:
            _require_eager(torch.npu)
            boundaries = _context_cpu_boundaries(cu_seqlens, cu_seqlens_cpu)
            metadata = build_contiguous_metadata(
                boundaries, rank=self.rank, world_size=self.world_size, partition_layout=partition_layout,
            )
            if torch.npu.current_stream(state.device) != state.stream:
                raise ValueError("KCP batch metadata must be created on the context's stream")
            local = torch.tensor(metadata.cu_seqlens, dtype=torch.int32, device=state.device)
            pre = torch.tensor((metadata.pre_num_ranks,), dtype=torch.int64, device="cpu")
            post = torch.tensor((metadata.post_num_ranks,), dtype=torch.int64, device="cpu")
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            error = exc if isinstance(exc, NotImplementedError) else str(exc)
        _agree(state.group, metadata.global_cu_seqlens if metadata is not None else None, error)
        self._batch_id += 1
        return FlashKdaCpContext(
            self, metadata, local_cu_seqlens=local, pre_num_ranks_by_part=pre,
            post_num_ranks_by_part=post, exchange_mode=state.exchange_mode if metadata.exchange_mode else 0,
            batch_id=self._batch_id,
        )

    def check_completion(self):
        self._shmem.check_completion()

    def close(self):
        self._shmem.close()


def create_flash_kda_cp_session(*, cp_group, num_heads):
    """Create the configured SHMEM forward window once for the CP group."""
    import socket

    import torch
    import torch.distributed as dist

    from ._kcp_cp_metadata import KCP_FORWARD_MODES
    from ._kcp_shmem import _reports, open_shmem_session

    if not dist.is_initialized() or cp_group is None or dist.get_rank(cp_group) < 0:
        raise ValueError("an initialized CP process group containing this process is required")
    group = _control_group(cp_group)
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    mode = os.environ.get("FLA_NPU_KCP_SHMEM_ENGINE", "mte")
    exchange_mode = KCP_FORWARD_MODES.get(os.environ.get("FLA_NPU_KCP_EXCHANGE_MODE", "all_gather_em"))
    transport = {"mte": 1, "rdma": 2, "mte-roce": 3}.get(mode)
    error = None
    reserve_reverse = False
    try:
        if transport is None:
            raise ValueError("FLA_NPU_KCP_SHMEM_ENGINE must be mte, rdma or mte-roce")
        if exchange_mode is None:
            raise ValueError("FLA_NPU_KCP_EXCHANGE_MODE must select a supported SHMEM forward mode")
        _require_eager(torch.npu)
        if world < 2 or type(num_heads) is not int or not 1 <= num_heads <= 128:
            raise ValueError("KCP SHMEM context needs multiple ranks and 1–128 value heads")
        device = torch.device("npu", torch.npu.current_device())
        device_name = torch.npu.get_device_name(device).lower()
        if "950" not in device_name and not device_name.startswith(("ascend910b", "ascend910c", "ascend910_93")):
            raise ValueError("KCP SHMEM requires a supported Ascend 910 or 950 device")
        _check_kcp_symbols("aclnnFlashKdaCpFwd")
        if exchange_mode == 1 and "950" in device_name:
            try:
                _check_kcp_symbols("aclnnFlashKdaCpBwd")
            except RuntimeError:
                pass  # The scoped forward-only wheel has no reverse OPP.
            else:
                reserve_reverse = True
    except (TypeError, ValueError, RuntimeError) as exc:
        error = exc if isinstance(exc, NotImplementedError) else str(exc)
    _agree(group, (mode, num_heads, exchange_mode, reserve_reverse), error)

    placement = _reports(group, (socket.gethostname(), device.index))
    if len(set(placement)) != world or (transport == 1 and len({host for host, _ in placement}) != 1):
        raise ValueError("KCP SHMEM needs distinct devices and MTE requires a single host in this build")
    # Keep logical CP ordering independent of the physical PE placement.
    physical_order = {member: pe for pe, member in enumerate(sorted(placement))}
    rank_to_pe = tuple(physical_order[member] for member in placement)
    shmem = open_shmem_session(
        device, rank, group, tuple(placement), heads=num_heads, transport=transport,
        rank_to_pe=rank_to_pe, exchange_mode=exchange_mode, reserve_reverse=reserve_reverse,
    )
    return FlashKdaCpSession(shmem, rank, world, num_heads)


def build_flash_kda_cp_context(cu_seqlens, *, session, partition_layout="contiguous",
                               cu_seqlens_cpu=None):
    """Bind a batch's global packed boundaries to an existing SHMEM session."""
    if not isinstance(session, FlashKdaCpSession):
        raise TypeError("session must come from create_flash_kda_cp_session")
    return session._bind_batch(cu_seqlens, partition_layout, cu_seqlens_cpu=cu_seqlens_cpu)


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
                 initial_state=None, scale=None, layout="BSND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                 use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False, lower_bound=-5.0,
                 output_final_state=False, return_intermediate_states=False,
                 disable_recompute=False) -> FlashKdaCpFwdResult:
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
                     allow_neg_eigval, output_final_state, return_intermediate_states, disable_recompute)
            if any(type(flag) is not bool for flag in flags):
                raise ValueError("flash_kda_cp activation and output flags must be bool")
            if (initial_state is not None or return_intermediate_states or allow_neg_eigval
                    or not (use_qk_l2norm_in_kernel and use_gate_in_kernel and use_beta_sigmoid_in_kernel)):
                raise NotImplementedError("flash_kda_cp requires zero initial state and in-kernel Q/K, gate and beta activation")
            if lower_bound is None:
                raise NotImplementedError("flash_kda_cp currently requires SafeSigmoid gate")
            if not isinstance(lower_bound, (float, int)) or not -5 <= lower_bound < 0 or (
                struct.unpack("=f", struct.pack("=f", lower_bound))[0] == 0.0
            ):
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
                if shmem.exchange_mode != 1:
                    raise NotImplementedError("KCP training caches require a SHMEM AllGather session")
                if "950" not in torch.npu.get_device_name(shmem.device).lower():
                    raise NotImplementedError("KCP training caches currently require Ascend 950")
                save_policy = 2 if disable_recompute else 1
            struct.pack("=f", scale)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            error = exc if isinstance(exc, NotImplementedError) else str(exc)
        options = None if error is not None else (float(scale), output_final_state, heads, float(lower_bound))
        _agree_forward(shmem.group, options, error, batch_id=cp_context.batch_id,
                       exchange_mode=cp_context.exchange_mode, save_policy=save_policy)
        alpha, bias = tensors[-2:]
        bias = None if bias is None else bias.reshape(heads, 128)
        inputs = tuple(tensor.detach() for tensor in raw_inputs)
        result = shmem.gather_forward(
            *inputs, alpha, bias, output_final_state, cp_context,
            scale=float(scale), lower_bound=float(lower_bound),
            layout={"BNSD": 0, "BSND": 1, "TND": 2, "NTD": 3}[layout],
            save_training=save_policy != 0, disable_recompute=save_policy == 2,
        )
        return FlashKdaCpFwdResult(*result)


def flash_kda_cp_bwd(
    q, k, v, g, beta, grad_out, *, cp_context, H0, aqk, akk,
    q_hat=None, k_hat=None, q_rstd=None, k_rstd=None, beta_eff=None,
    gk=None, w=None, qg=None, kg=None, v_new=None, h=None,
    A_log=None, dt_bias=None, initial_state=None, grad_final_state=None,
    scale=None, layout="BSND", use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False, lower_bound=-5.0,
    disable_recompute=False,
) -> FlashKdaCpBwdResult:
    """Run the paired explicit SHMEM backward with the named forward caches."""
    import torch

    if not isinstance(cp_context, FlashKdaCpContext):
        raise TypeError("cp_context must come from build_flash_kda_cp_context")
    session = cp_context.session
    shmem = session._shmem
    if shmem.handle is None:
        raise ValueError("FlashKdaCpSession is closed")
    error, signature = None, None
    with torch.npu.device(shmem.device):
        try:
            _require_eager(torch.npu)
            if (not shmem.reserve_reverse or shmem.exchange_mode != 1
                    or shmem.stream != torch.npu.current_stream(shmem.device)):
                raise NotImplementedError("KCP backward requires an Ascend 950 AllGather session on its creation stream")
            if type(disable_recompute) is not bool:
                raise ValueError("disable_recompute must be bool")
            if (initial_state is not None or grad_final_state is not None or allow_neg_eigval is not False
                    or any(flag is not True for flag in
                           (use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel))):
                raise NotImplementedError("KCP backward requires the paired forward's initial-state and activation settings")
            if not isinstance(lower_bound, (float, int)) or not -5 <= lower_bound < 0 or (
                struct.unpack("=f", struct.pack("=f", lower_bound))[0] == 0.0
            ):
                raise ValueError("lower_bound must be in [-5, 0) and remain negative in FP32")
            inputs = _gather_bnsd_inputs(layout, q, k, v, g, beta)
            heads, tokens = inputs[0].shape[1], cp_context.metadata.num_tokens
            if not 1 <= heads <= session.num_heads:
                raise ValueError("value heads exceed the SHMEM session capacity")
            inputs, scale = _prepare_inputs(
                shmem.device, heads, tokens, *inputs, A_log, dt_bias, scale, False,
                allow_strided_inputs=True,
            )
            struct.pack("=f", scale)
            _, _, local_v, local_gate, local_beta, alpha, bias = inputs
            grad_shape = (tokens, heads, 128) if layout in ("TND", "NTD") else (1, tokens, heads, 128)
            if grad_out is not None and (
                not isinstance(grad_out, torch.Tensor) or grad_out.shape != grad_shape
                or grad_out.dtype != torch.bfloat16 or grad_out.device != shmem.device
            ):
                raise ValueError("grad_out must match the paired forward's BF16 output shape and device")
            bf16, fp32 = torch.bfloat16, torch.float32
            panel = (1, heads, tokens, 128)
            matrix = (1, heads, tokens, 32)
            scalars = (1, heads, tokens)
            cache_shapes = (
                (H0, (1, heads, 128, 128), fp32), (aqk, matrix, bf16), (akk, matrix, bf16),
                (q_hat, panel, bf16), (k_hat, panel, bf16), (q_rstd, scalars, fp32),
                (k_rstd, scalars, fp32), (beta_eff, scalars, fp32),
            )
            if disable_recompute:
                cache_shapes += (
                    (gk, panel, fp32), (w, panel, bf16), (qg, panel, bf16), (kg, panel, bf16),
                    (v_new, panel, bf16), (h, (cp_context.metadata.num_chunks, heads, 128, 128), bf16),
                )
            elif any(cache is not None for cache in (gk, w, qg, kg, v_new, h)):
                raise ValueError("KCP backward expects the six recompute cache slots to be empty")
            if any(not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype
                   or tensor.device != shmem.device or not tensor.is_contiguous() or tensor.requires_grad
                   for tensor, shape, dtype in cache_shapes):
                raise ValueError("KCP backward caches must match the paired forward and recompute policy")
            signature = (cp_context.batch_id, cp_context.exchange_mode, heads, float(scale), float(lower_bound),
                         layout, str(local_gate.dtype), str(local_beta.dtype), bias is not None, disable_recompute)
        except (TypeError, ValueError, RuntimeError, OverflowError, IndexError) as exc:
            error = str(exc)
        _agree(shmem.group, signature, error)
        # The native backward consumes fixed head-major raw V/g/beta and token-major dOut.
        grad = torch.zeros(grad_shape, dtype=bf16, device=shmem.device) if grad_out is None else grad_out.detach()
        output_grad = grad.reshape(1, tokens, heads, 128).contiguous()
        bias = None if bias is None else bias.reshape(heads, 128)
        full = (local_v.contiguous(), local_gate.contiguous(), local_beta.contiguous(), q_hat, k_hat,
                q_rstd, k_rstd, alpha, bias, h, v_new, H0)
        dv, dq, dk, dg, dbeta, d_alpha, d_bias = shmem._launch_reverse(
            cp_context, (aqk, qg, kg, w, output_grad, akk, gk, beta_eff), full_inputs=full,
            scale=float(scale), lower_bound=float(lower_bound),
        )
    local = (dq, dk, dv, dg, dbeta)
    if layout in ("BSND", "TND"):
        local = tuple(value.transpose(1, 2) for value in local)
    if layout in ("TND", "NTD"):
        local = tuple(value.squeeze(0) for value in local)
    return FlashKdaCpBwdResult(*local, d_alpha, None if d_bias is None else d_bias.reshape_as(dt_bias))


def _prepare_inputs(device, heads, tokens, q, k, v, g, beta, A_log, dt_bias, scale, output_final_state, *,
                    allow_strided_inputs=False):
    import torch

    inputs = (q, k, v, g, beta, A_log) + (() if dt_bias is None else (dt_bias,))
    if any(not isinstance(value, torch.Tensor) for value in inputs):
        raise TypeError("q, k, v, g, beta and A_log must be tensors")
    if q.shape != (1, heads, tokens, 128) or str(q.device) != str(device):
        raise ValueError("q shape and device must match the CP batch")
    q, k, v, g, beta, A_log = (value.detach() for value in inputs[:6])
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
    if tuple(a_log.shape) != (heads,):
        errors.append("A_log must be [H]")
    if bias is not None and tuple(bias.shape) not in ((heads, 128), (heads * 128,)):
        errors.append("dt_bias must be [H,128] or [H*128]")
    for name, tensor in zip(("q", "k", "v", "g", "beta", "A_log"),
                            (q, k, v, g, beta, a_log)):
        dtype = torch.bfloat16 if name in ("q", "k", "v") else torch.float32
        if tensor.dtype != dtype and not (allow_bf16_gate and name in ("g", "beta") and tensor.dtype == torch.bfloat16):
            errors.append(f"{name} has unsupported dtype")
    tensors = (q, k, v, g, beta, a_log) + (() if bias is None else (bias,))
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
                 str(beta.dtype), tuple(a_log.shape), None if bias is None else tuple(bias.shape),
                 float(scale) if isinstance(scale, (float, int)) else repr(scale), final, formats)
    return signature, errors
