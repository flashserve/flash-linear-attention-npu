# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ascend C backed FLA NPU operators.

Public calls use the Stable-ABI launcher exclusively. Importing the wrappers
does not import torch; launcher and dispatcher registration errors are reported
when an operator is first resolved.
"""

from __future__ import annotations

import functools
import inspect
import os
import sys
import types
import warnings
from typing import Callable, Optional

from ..._backend_policy import validate_backend_environment
from . import _stable

_ASCENDC_OPS = (
    "npu_fast_gelu_custom",
    "npu_fast_gelu_custom_backward",
    "npu_causal_conv1d",
    "npu_causal_conv1d_fn",
    "npu_causal_conv1d_update",
    "npu_causal_conv1d_bwd",
    "npu_prepare_wy_repr_bwd_full",
    "npu_prepare_wy_repr_bwd",
    "npu_chunk_gated_delta_rule_bwd_dhu",
    "npu_chunk_gated_delta_rule_bwd",
    "npu_chunk_gated_delta_rule_fwd_prepare",
    "npu_chunk_gated_delta_rule_bwd_finalize",
    "npu_chunk_bwd_dv_local",
    "npu_pre_process_bwd_kernel_merged",
    "npu_chunk_gdn_bwd_intra",
    "npu_prepare_wy_repr_bwd_da",
    "npu_chunk_bwd_dqkwg",
    "npu_chunk_fwd_o",
    "npu_chunk_gated_delta_rule_fwd_h",
    "npu_pre_process_fwd_kernel_merged",
    "npu_chunk_fwd_h",
    "npu_chunk_kda_fwd_finalize",
    "npu_chunk_kda_fwd_prepare",
    "npu_recompute_w_u_fwd",
    "npu_recurrent_gated_delta_rule",
    "npu_chunk_gated_delta_rule_fwd",
    "npu_chunk_local_cumsum",
    "npu_chunk_scaled_dot_kkt",
    "npu_solve_tri",
    "npu_chunk_kda_fwd",
    "npu_chunk_kda_bwd",
    "npu_chunk_kda_bwd_intra",
    "npu_chunk_kda_bwd_recompute",
    "npu_chunk_kda_bwd_prepare",
    "npu_chunk_kda_bwd_finalize",
    "npu_merge_fwd_bwd_kernel",
    "npu_kda_gate_cumsum",
    "npu_recurrent_kda",
    "npu_kda_recoverssm_commit_compact_fused",
    "npu_vdn_forward",
)

BACKWARD_OPS = {
    "fast_gelu_custom": "fast_gelu_custom_backward",
    "npu_fast_gelu_custom": "npu_fast_gelu_custom_backward",
    "causal_conv1d": "causal_conv1d_bwd",
    "causal_conv1d_fn": "causal_conv1d_bwd",
    "npu_causal_conv1d": "npu_causal_conv1d_bwd",
    "npu_causal_conv1d_fn": "npu_causal_conv1d_bwd",
}

# ACLNN 直接写 tensor storage 时，dispatcher 不会自动发现所有副作用。
# 这里集中声明被修改的参数，由 direct-op wrapper 负责 grad 限制和版本计数。
MUTATED_ARGUMENTS = {
    "causal_conv1d": ("conv_states",),
    "causal_conv1d_fn": ("conv_states",),
    "causal_conv1d_update": ("conv_state",),
    "npu_causal_conv1d": ("conv_states",),
    "npu_causal_conv1d_fn": ("conv_states",),
    "npu_causal_conv1d_update": ("conv_state",),
    "npu_recurrent_kda": ("initial_state",),
    "npu_kda_recoverssm_commit_compact_fused": ("conv", "state"),
    "kda_recoverssm_commit_compact_fused": ("conv", "state"),
    "recurrent_gated_delta_rule": ("state",),
    "npu_recurrent_gated_delta_rule": ("state",),
    "npu_merge_fwd_bwd_kernel": ("h",),
}

# Some mutable operators only write the state tensor for some argument values,
# and the value comes straight from the caller's own arguments.  Declaring that
# flag as ``(argument_name, default)`` lets the mutation wrapper read it from
# the positional/keyword arguments directly, instead of running
# ``inspect.signature().bind(...)`` (with ``apply_defaults``) on every call.
# Only operators whose "did this call mutate?" answer is not derivable from a
# single argument need the older ``MUTATION_PREDICATES`` lambda escape hatch.
MUTATION_FLAGS = {
    # Ascend950/910b: `inplace_final_state=False` makes the operator write into
    # a scratch state and return it, leaving the caller's tensor untouched.
    "npu_recurrent_kda": ("inplace_final_state", True),
}

# Escape hatch for mutation conditions that need more than one argument.
MUTATION_PREDICATES: dict[str, Callable[[dict], bool]] = {}

_POSITIONAL_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _mutation_plan(name: str, signature: inspect.Signature):
    """Precompute how to decide the mutation contract for one operator.

    Declared flags are validated against the real signature here, once, so a
    wrong default fails loudly at first use instead of silently skipping (or
    adding) a version bump on the hot path.

    Called once per wrapped operator.  It is deliberately *not* cached by
    signature: hashing a 20-argument ``inspect.Signature`` costs ~30us, which
    would land on every call and dwarf everything this avoids.

    Returns ``(mutated_args, flag)``, each entry ``(name, position, default)``:
    ``position`` is the index a positional call puts the argument at, or None
    for an argument that can only be passed by keyword, and ``default`` is what
    the signature supplies when the call omits it.  Reading a call this way
    replaces ``Signature.bind(..., apply_defaults=True)``, which cost ~12us on
    a decode operator's fifteen parameters and ran on every call: a decode step
    reaches these wrappers a few dozen times.
    """

    positional_names = [
        parameter.name for parameter in signature.parameters.values()
        if parameter.kind in _POSITIONAL_KINDS
    ]

    def reader(argument: str):
        parameter = signature.parameters.get(argument)
        if parameter is None:
            raise RuntimeError(
                f"{name}: {argument!r} is not an argument of this operator")
        position = None
        if parameter.kind in _POSITIONAL_KINDS:
            position = positional_names.index(parameter.name)
        default = parameter.default
        return (argument, position,
                None if default is inspect.Parameter.empty else default)

    mutated_args = tuple(reader(argument)
                         for argument in MUTATED_ARGUMENTS.get(name, ()))

    flag = None
    declared = MUTATION_FLAGS.get(name)
    if declared is not None:
        flag_name, flag_default = declared
        parameter = signature.parameters.get(flag_name)
        if parameter is None:
            raise RuntimeError(
                f"{name}: MUTATION_FLAGS names unknown argument {flag_name!r}")
        if (parameter.default is not inspect.Parameter.empty
                and bool(parameter.default) != bool(flag_default)):
            raise RuntimeError(
                f"{name}: MUTATION_FLAGS[{flag_name!r}] default "
                f"{flag_default!r} disagrees with the operator signature "
                f"default {parameter.default!r}")
        flag = reader(flag_name)
    return mutated_args, flag


def _argument_value(reader, args, kwargs):
    """One declared argument's value, with the signature's default filled in."""

    name, position, default = reader
    if position is not None and len(args) > position:
        return args[position]
    if name in kwargs:
        return kwargs[name]
    return default


def _resolve_mutation(plan, signature, predicate, args, kwargs):
    """Return ``(mutated_tensors, used_fast_path)`` for one call.

    The mutated tensors and the declared flag are read straight out of the
    caller's arguments, in every call form (positional, keyword or mixed), so a
    decode step never pays for a full ``signature.bind``.  The bind remains the
    reference for the operators that still need a lambda predicate, which is
    the only case that has to see every argument's default at once.
    """

    mutated_args, flag = plan
    if flag is not None and not _argument_value(flag, args, kwargs):
        return [], True
    if predicate is None:
        return ([_argument_value(reader, args, kwargs)
                 for reader in mutated_args], True)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    if not predicate(bound.arguments):
        return [], False
    return [bound.arguments[argument] for argument, _, _ in mutated_args], False

_DEPRECATED_OPS = frozenset({
    "npu_prepare_wy_repr_bwd",
    "npu_prepare_wy_repr_bwd_da",
    "npu_prepare_wy_repr_bwd_full",
    "npu_chunk_bwd_dqkwg",
    "npu_chunk_bwd_dv_local",
    "npu_chunk_local_cumsum",
    "npu_chunk_scaled_dot_kkt",
    "npu_recompute_w_u_fwd",
    "npu_kda_gate_cumsum",
    "npu_chunk_kda_bwd_intra",
})

_DEPRECATED_OPS_REPLACEMENTS = {
    "npu_prepare_wy_repr_bwd": "the fused npu_chunk_gated_delta_rule_bwd",
    "npu_prepare_wy_repr_bwd_da": "the fused npu_chunk_gated_delta_rule_bwd",
    "npu_prepare_wy_repr_bwd_full": "the fused npu_chunk_gated_delta_rule_bwd",
    "npu_chunk_bwd_dqkwg": "the fused npu_chunk_gated_delta_rule_bwd",
    "npu_chunk_bwd_dv_local": "the fused npu_chunk_gated_delta_rule_bwd",
    "npu_chunk_local_cumsum": "the fused npu_chunk_gated_delta_rule_fwd",
    "npu_chunk_scaled_dot_kkt": "the fused npu_chunk_gated_delta_rule_fwd",
    "npu_recompute_w_u_fwd": "the fused npu_chunk_gated_delta_rule_fwd / npu_chunk_gated_delta_rule_bwd",
    "npu_kda_gate_cumsum": "the fused npu_chunk_kda_fwd",
    "npu_chunk_kda_bwd_intra": "the fused npu_chunk_kda_bwd",
}

_DIRECT_RUNTIME_READY = False
_DIRECT_RUNTIME_ERROR: Optional[Exception] = None


def _prepare_direct_runtime(*, raise_on_error: bool = True) -> None:
    """Prepare embedded OPP paths and load custom op_api libraries."""

    global _DIRECT_RUNTIME_ERROR, _DIRECT_RUNTIME_READY
    if _DIRECT_RUNTIME_READY:
        return

    try:
        import fla_npu

        fla_npu.load_ascendc_opapi_libraries()
    except Exception as exc:
        _DIRECT_RUNTIME_ERROR = exc
        if raise_on_error:
            raise RuntimeError(
                "Unable to initialize fla_npu Ascend C op_api libraries. "
                "Please source the CANN set_env.sh before importing "
                "fla_npu.ops.ascendc or calling Ascend C operators."
            ) from exc
    else:
        _DIRECT_RUNTIME_ERROR = None
        _DIRECT_RUNTIME_READY = True


@functools.lru_cache(maxsize=None)
def _get_direct_op(name: str):
    validate_backend_environment()
    _prepare_direct_runtime()
    op = _get_stable_op(name)
    BACKENDS[name] = "stable"
    if _trace_enabled():
        print(f"[fla-npu] {name}: stable", file=sys.stderr)
    # Hot wrappers enforce their own state contract. Applying it twice would
    # increment a tensor version twice for one in-place call.
    if getattr(op, "_fla_npu_inplace_contract", False):
        return op
    return _wrap_mutable_direct_op(name, op)


# Retained for diagnostics: every successfully resolved entry is Stable ABI.
BACKENDS: dict[str, str] = {}


def _trace_enabled() -> bool:
    value = os.environ.get("FLA_NPU_STABLE_TRACE")
    return value is not None and value.upper() in {"1", "TRUE", "YES", "ON"}


def _get_stable_op(name: str):
    """Resolve a public wrapper and its actual dispatcher registration."""

    if name not in _ASCENDC_OPS:
        raise AttributeError(f"fla_npu.ops.ascendc has no Ascend C op {name}.")
    try:
        op = getattr(_stable, name)
        _stable._op(name)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to resolve {name} through the required Stable-ABI launcher. "
            "Install a complete matching fla_npu wheel and a supported "
            f"torch/torch_npu runtime. Cause: {exc}"
        ) from exc
    return op


# Both of these are module handles and plain functions, so caching them is
# safe; the wrapper used to `import torch` and walk
# `torch.autograd.graph.increment_version` on every call, and a decode step
# reaches these wrappers a few dozen times.
_TORCH = None
_INCREMENT_VERSION = None


def _torch_runtime():
    """The torch module, imported once."""

    global _TORCH
    if _TORCH is None:
        try:
            import torch
        except Exception as exc:
            raise RuntimeError(
                "Mutable Ascend C operators require the torch Python runtime."
            ) from exc
        _TORCH = torch
    return _TORCH


def _increment_version():
    """``torch.autograd.graph.increment_version``, resolved once."""

    global _INCREMENT_VERSION
    if _INCREMENT_VERSION is None:
        _INCREMENT_VERSION = _torch_runtime().autograd.graph.increment_version
    return _INCREMENT_VERSION


def _wrap_mutable_direct_op(name: str, op: Callable) -> Callable:
    mutated_names = MUTATED_ARGUMENTS.get(name, ())
    if not mutated_names:
        return op

    signature = inspect.signature(op)
    # Validate and precompute the mutation plan once, at wrap time.
    plan = _mutation_plan(name, signature)
    predicate = MUTATION_PREDICATES.get(name)

    @functools.wraps(op)
    def wrapper(*args, **kwargs):
        torch = _torch_runtime()

        raw_mutated, _used_fast_path = _resolve_mutation(
            plan, signature, predicate, args, kwargs)

        mutated_tensors = [
            tensor for tensor in raw_mutated if isinstance(tensor, torch.Tensor)
        ]
        for tensor in mutated_tensors:
            if tensor.requires_grad:
                raise RuntimeError(
                    f"{name} mutates state tensors in place. Mutable state tensors "
                    "must not require gradients; use a functional state API for training."
                )

        result = op(*args, **kwargs)
        if mutated_tensors:
            _increment_version()(mutated_tensors)
        return result

    return wrapper


def _make_raw_wrapper(name: str) -> Callable:
    # Bound on the first call, then called directly.  `_get_direct_op` is
    # lru_cached and records which backend answers this operator, so resolving
    # once keeps that bookkeeping identical while taking a Python call and a
    # cache lookup off every invocation of a hot operator.
    bound: list[Callable] = []

    @functools.wraps(_get_direct_op)
    def wrapper(*args, **kwargs):
        if not bound:
            if name in _DEPRECATED_OPS:
                warnings.warn(
                    f"fla_npu.ops.ascendc.{name} is a deprecated API "
                    f"and will be removed on January 15, 2027 (v26.12.0). Use "
                    f"{_DEPRECATED_OPS_REPLACEMENTS.get(name, 'the fused operator')} "
                    f"instead.",
                    FutureWarning,
                    stacklevel=2,
                )
            bound.append(_get_direct_op(name))
            # The backend is fixed for the life of the process, so hand the
            # module-level names straight to it: this frame plus the
            # *args/**kwargs re-expansion is ~3us of the host time per call,
            # measured in probes/wrapper_mystery.py (M8 vs M9), on a decode
            # path that walks these operators some thirty times a step.
            resolved = bound[0]
            globals()[name] = resolved
            public_name = _strip_npu_prefix(name)
            if globals().get(public_name) is wrapper:
                globals()[public_name] = resolved
        return bound[0](*args, **kwargs)

    wrapper.__name__ = name
    wrapper.__qualname__ = name
    wrapper.__doc__ = f"Call the direct Ascend C binding for {name}."
    # Stable wrappers own the published parameter/default/annotation contract.
    # Reading their signatures is safe before torch or the launcher is loaded.
    wrapper.__signature__ = inspect.signature(getattr(_stable, name))
    return wrapper


def _strip_npu_prefix(name: str) -> str:
    return name[4:] if name.startswith("npu_") else name


def _has_tensor_requiring_grad(*values) -> bool:
    try:
        import torch
    except Exception:
        return False

    for value in values:
        if isinstance(value, torch.Tensor) and value.requires_grad:
            return True
    return False


class _FastGeluCustomFunction:
    @staticmethod
    def apply(input_tensor):
        import torch

        class Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, self):
                ctx.save_for_backward(self)
                return _get_direct_op("npu_fast_gelu_custom")(self)

            @staticmethod
            def backward(ctx, grad):
                (self,) = ctx.saved_tensors
                return _get_direct_op("npu_fast_gelu_custom_backward")(grad, self)

        return Function.apply(input_tensor)


def fast_gelu_custom(input_tensor):
    """FastGELU with automatic binding to its custom backward operator."""

    if _has_tensor_requiring_grad(input_tensor):
        return _FastGeluCustomFunction.apply(input_tensor)
    return _get_direct_op("npu_fast_gelu_custom")(input_tensor)


def vdn_forward_from_features(
        q, k, v, beta, bounds, *, frame_mean, down_weight, up_weight, dt_bias,
        a_log, text_k=None, text_v=None, text_beta=None, short_conv=None,
        frame_size=None, frame_tile=None, value_first=False):
    """Compute the VDN readout from frame means and optional projected text.

    Q/K/V are BF16 [F,H,S,128] views of [F,S,H,128]. Each CPU int64
    bounds row contains an inclusive window [lo, hi] around that frame.
    Supply text K/V as [L,H,128] and text beta as [L,H] or [L,H,1].
    For short convolution pass K/V spatial and temporal weight pairs in
    short_conv and set frame_size to (height, width).

    Returns BF16 [F,H,S,128]. Run under inference_mode or no_grad with
    matmul and convolution HF32 off. value_first has no effect.
    """

    import torch

    if torch.is_grad_enabled():
        raise ValueError("vdn_forward_from_features requires an inference or no_grad context")
    if q.ndim != 4 or q.device.type != "npu" or q.dtype != torch.bfloat16:
        raise ValueError("VDN requires BF16 NPU video Q/K/V with shape [F,H,S,128]")
    frames, heads, tokens, dim = q.shape
    if not (1 <= frames <= 1024 and 1 <= heads <= 64 and tokens > 0 and dim == 128):
        raise ValueError("VDN requires 1 <= F <= 1024, 1 <= H <= 64, positive S and D=128")
    projection = _stable._vdn_validate_projection(q, frame_mean, down_weight, up_weight, dt_bias, a_log)
    if frame_tile is not None and (type(frame_tile) is not int or frame_tile < 1 or frame_tile & (frame_tile - 1)):
        raise ValueError("frame_tile must be a positive power of two")
    length = _stable._vdn_validate_text(q, text_k, text_v, text_beta)
    grid, weights = _stable._vdn_validate_video(q, k, v, beta, bounds, short_conv, frame_size)
    if not torch.npu.get_device_name(q.device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        raise RuntimeError("VDN requires an Ascend 910B or 910C device")
    if torch.npu.matmul.allow_hf32 or torch.npu.conv.allow_hf32:
        raise ValueError("the FP32 VDN frontend requires HF32 disabled")

    with torch.npu.device(q.device), torch.autocast(device_type=q.device.type, enabled=False):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("VDN does not support stream capture")
        if length:
            # The direct operator takes [H,L]. Keep the model's projected storage.
            if text_beta.ndim == 3:
                text_beta = text_beta.squeeze(-1)
            text_beta = text_beta.transpose(0, 1)
            if (any(t.data_ptr() % 32 or not _stable._vdn_fits_text_layout(t, key_or_value=True)
                    for t in (text_k, text_v))
                    or not _stable._vdn_fits_text_layout(text_beta, key_or_value=False)):
                raise ValueError("text K/V require aligned rows and all text strides must fit signed 32-bit offsets")
        else:
            text_k = text_v = text_beta = None
        if (not all(t.is_contiguous() for t in projection)
                or any(t.data_ptr() % 32 for t in (frame_mean, down_weight, up_weight, dt_bias))):
            raise ValueError("alpha operands must be contiguous, with 32-byte aligned mean, weights and bias")

        k_spatial, k_temporal = weights.get("k", (None, None))
        v_spatial, v_temporal = weights.get("v", (None, None))
        # Use the provider selected by the active wheel layer.
        return globals()["npu_vdn_forward"](
            q, k, v, beta, bounds.contiguous().to(q.device),
            frame_mean, down_weight, up_weight, dt_bias.view(-1), a_log,
            text_k, text_v, text_beta, k_spatial, k_temporal, v_spatial, v_temporal,
            grid_h=grid[0], grid_w=grid[1], frame_tile=min(frame_tile or 0, 1024),
        )


def causal_conv1d(
    x,
    weight,
    bias=None,
    conv_states=None,
    *,
    query_start_loc=None,
    cache_indices=None,
    initial_state_mode=None,
    num_accepted_tokens=None,
    activation_mode=0,
    pad_slot_id=-1,
    run_mode=0,
    head_num=0,
):
    """Deprecated causal conv1d API kept for source compatibility.

    This preserves the pre-``bd55f7c`` signature and automatic backward binding
    for the supported prefill path. ``conv_states`` is mutable state in every
    mode and must not require gradients.
    """

    warnings.warn(
        "fla_npu.ops.ascendc.causal_conv1d is a deprecated compatibility API "
        "and will be removed on January 15, 2027 (v26.12.0). Use causal_conv1d_fn or "
        "causal_conv1d_update instead.",
        FutureWarning,
        stacklevel=2,
    )
    can_bind_backward = (
        run_mode == 0
        and activation_mode == 0
        and query_start_loc is None
        and cache_indices is None
        and initial_state_mode is None
        and num_accepted_tokens is None
        and _has_tensor_requiring_grad(x, weight, bias)
    )
    if not can_bind_backward:
        return _get_direct_op("npu_causal_conv1d")(
            x=x,
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            initial_state_mode=initial_state_mode,
            num_accepted_tokens=num_accepted_tokens,
            activation_mode=activation_mode,
            pad_slot_id=pad_slot_id,
            run_mode=run_mode,
            head_num=head_num,
        )

    import torch

    class Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_, weight_, bias_, conv_states_):
            y = _get_direct_op("npu_causal_conv1d")(
                x=x_,
                weight=weight_,
                bias=bias_,
                conv_states=conv_states_,
                query_start_loc=query_start_loc,
                cache_indices=None,
                initial_state_mode=None,
                num_accepted_tokens=None,
                activation_mode=activation_mode,
                pad_slot_id=pad_slot_id,
                run_mode=run_mode,
                head_num=head_num,
            )
            tensors = [x_, weight_]
            ctx.has_bias = bias_ is not None
            if bias_ is not None:
                tensors.append(bias_)
            ctx.activation_mode = activation_mode
            ctx.save_for_backward(*tensors)
            return y

        @staticmethod
        def backward(ctx, grad):
            saved = list(ctx.saved_tensors)
            x_ = saved.pop(0)
            weight_ = saved.pop(0)
            bias_ = saved.pop(0) if ctx.has_bias else None
            dx, dw, db, _ = _get_direct_op("npu_causal_conv1d_bwd")(
                x=x_,
                y=None if ctx.activation_mode == 0 else None,
                weight=weight_,
                dy=grad,
                initial_state=None,
                dht=None,
                query_start_loc=None,
                activation=0,
                input_layout="BSH",
            )
            return dx, dw, (db if bias_ is not None else None), None

    return Function.apply(x, weight, bias, conv_states)


_TORCH_NPU_COMPAT_OPS = tuple(
    name for name in _ASCENDC_OPS
    if name not in {"npu_chunk_fwd_h", "npu_chunk_kda_fwd_finalize",
                    "npu_chunk_kda_fwd_prepare", "npu_pre_process_bwd_kernel_merged"}
)

def install_torch_npu_ops_compat() -> None:
    """Expose wrappers through the compatibility ``torch_npu.ops`` namespace."""

    try:
        import torch_npu
    except Exception:
        return

    ops = getattr(torch_npu, "ops", None)
    if ops is None:
        ops = types.SimpleNamespace()
        setattr(torch_npu, "ops", ops)

    for name in _TORCH_NPU_COMPAT_OPS:
        setattr(ops, name, globals()[name])
        setattr(ops, _strip_npu_prefix(name), globals()[_strip_npu_prefix(name)])

# Kept for diagnostic callers; Stable-only execution never records a fallback.
FALLBACKS: dict[str, int] = {}

for _name in _ASCENDC_OPS:
    globals()[_name] = _make_raw_wrapper(_name)
    globals().setdefault(_strip_npu_prefix(_name), globals()[_name])

validate_backend_environment()
_prepare_direct_runtime(raise_on_error=False)

__all__ = [
    "FALLBACKS",
    "install_torch_npu_ops_compat",
    "vdn_forward_from_features",
    "BACKENDS",
    "BACKWARD_OPS",
    "MUTATED_ARGUMENTS",
    "MUTATION_FLAGS",
    *sorted(set(_ASCENDC_OPS)),
    *sorted({_strip_npu_prefix(name) for name in _ASCENDC_OPS}),
]


# Only the public package routes across layers; private providers stay isolated.
if (__name__ == "fla_npu.ops.ascendc"
        and getattr(sys.modules.get("fla_npu"), "_WHEEL_LAYER_PLAN", None)):
    from ..._wheel_layer_runtime import install_exports as _install_layer_exports
    _install_layer_exports(globals())

if __name__ == "fla_npu.ops.ascendc":
    _pair = getattr(sys.modules.get("fla_npu"), "_pair", None)
    if _pair is not None:
        _pair.expose_experimental_ops(globals())
