"""Stable-ABI backend (Phase 1).

Loads ``libfla_npu_stable.so`` (a plain shared object registered through
explicit Stable dispatcher registration) and exposes the public Python operator contract. This module contains no ABI-sensitive code: the only tensor objects
crossing the boundary are handled by torch's own dispatcher.

The mutation contract (version bump / requires_grad rejection) is *not*
provided by the dispatcher for these ops -- measured in Phase 1 -- so the
dispatch layer applies ``_wrap_mutable_direct_op`` unless a hot wrapper
already enforces the contract in its own frame.
RecurrentGDN delegates validation to the native operator and only bumps the
State version after a successful call.
"""

from __future__ import annotations

import os
import sys
import warnings


_LIB_ENV = "FLA_NPU_STABLE_LIB"


def _layer_context():
    root = sys.modules.get(__name__.split(".")[0])
    return getattr(root, "_WHEEL_LAYER_CONTEXT", None)


def _dispatcher():
    import torch
    context = _layer_context()
    return getattr(torch.ops, context["namespace"] if context else "fla_npu_stable")

# Lowest torch whose stable runtime symbols the launcher was verified against.
# Keep in sync with MIN_TORCH in scripts/npu_compat.py.
_MIN_TORCH = "2.7.1"
# Map logical (K, V) to a supported square tile on A2/A3.
_KDA_FWD_PAD_DIM = {(60, 60): 64, (64, 32): 64, (100, 100): 128}
_KDA_FWD_SUPPORTED_KV_DIMS = frozenset({64, 128})
_loaded_path: str | None = None
# ctypes handle of the loaded launcher; see _launcher_lib.
_lib_handle = None
_OP_CACHE: dict[str, object] = {}
# Cached objects for the hot path.  `torch`/`torch_npu` are plain module
# handles and the raw-stream accessor is a plain function: caching *those* is
# safe.  The stream itself is never cached -- that is what corrupted the vLLM
# run earlier, where a process-global stream pointer followed a different
# thread.
_torch = None
_torch_npu = None
_raw_stream_fn = None
# int[] argument cache: value tuple -> host int64 tensor (see _host_ints).
_INT_CACHE: dict[tuple, object] = {}
_INT_CACHE_MAX = 64
# Whether the loaded launcher hands its launches to torch_npu's task queue
# (see _enqueues_launch): that is what makes the non-flushing stream read legal.
_launcher_enqueues: bool | None = None
# None until the escape hatch has been read (see _nowait_allowed).
_nowait_ok: bool | None = None
# Values of FLA_NPU_STABLE_STREAM that mean "read the stream without draining
# the task queue" and "drain it first".  The older spellings stay accepted: the
# field harnesses and the released wheels set them, and both questions they
# encoded -- does the launcher queue the launch, may the read skip the drain --
# have one answer each in this design.
_NOWAIT_STREAM_VALUES = ("", "nowait", "launcher")
_BARRIER_STREAM_VALUES = ("accessor", "python", "python-tensor")
# The two stream accessors, resolved on first use (see _nowait_stream_fn and
# _barrier_stream_fn).
_nowait_stream = None
# torch.autograd.graph.increment_version, resolved on first use (see
# _bump_state): the hot wrappers bump a mutated state in their own frame.
_INCREMENT_VERSION = None

# The stable value conversions have no std::string support, so string enum
# arguments travel as int codes.  Every layout argument uses the same order --
# BSND, BNSD, TND, NTD -- which is what `stable/layout_math.h` assumes;
# tools/op_abi_parity.py checks these tables against the adapters' name tables.
_LAYOUT_CODES = {"BSND": 0, "BNSD": 1, "TND": 2, "NTD": 3}

_ENUM = {
    "npu_causal_conv1d_bwd": {"input_layout": {"BSND": 0, "BNSD": 1, "TND": 2, "NTD": 3, "BSH": 4}},
    "npu_chunk_fwd_o": {"output_layout": _LAYOUT_CODES},
    "npu_chunk_gated_delta_rule_fwd": {"layout": _LAYOUT_CODES},
    "npu_chunk_kda_bwd_intra": {"layout": {"BSND": 0, "BNSD": 1, "TND": 2}},
    "npu_chunk_kda_bwd_prepare": {"layout": _LAYOUT_CODES},
    "npu_chunk_kda_bwd": {"layout": _LAYOUT_CODES},
    "npu_chunk_kda_bwd_recompute": {"input_layout": _LAYOUT_CODES},
    "npu_chunk_kda_bwd_finalize": {"output_layout": _LAYOUT_CODES},
    "npu_chunk_kda_fwd": {"layout": _LAYOUT_CODES},
    "npu_chunk_kda_fwd_finalize": {"output_layout": _LAYOUT_CODES},
    "npu_chunk_kda_fwd_prepare": {"layout": _LAYOUT_CODES},
    # The recurrent KDA kernel only implements the two spellings the reference
    # accepts, so this op's table is the (BSND, TND) subset.
    "npu_recurrent_kda": {"layout": {"BSND": 0, "TND": 1}},
    "npu_chunk_gated_delta_rule_bwd": {"layout": _LAYOUT_CODES},
    "npu_chunk_local_cumsum": {"output_dtype": {"float32": 0,
                                                "bfloat16": 1}},
    "npu_solve_tri": {"layout": {"bsnd": 0, "bnsd": 1, "tnd": 2, "ntd": 3}},
}


def _lib_path() -> str:
    path = os.environ.get(_LIB_ENV) if not _layer_context() else None
    if path:
        return path
    # Wheels that ship the ABI-free launcher place it next to this module.
    bundled = os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), "libfla_npu_stable.so")
    if os.path.exists(bundled):
        return bundled
    raise RuntimeError(
        f"{_LIB_ENV} is not set and no bundled libfla_npu_stable.so was found")


def _capability(name: str) -> bool:
    """Ask the loaded launcher a yes/no question, once.

    Asked through ctypes because the answer decides what every later call puts
    in its ``stream`` slot, and asked *of the library* so that this glue and the
    launcher cannot disagree about it.
    """

    try:
        # A wrapper may ask before it has touched an op handle
        # (`npu_recurrent_kda` builds its argument list first), so the library
        # has to be loaded before it can be interrogated.
        load()
        import ctypes

        lib = ctypes.CDLL(_loaded_path)
        probe = getattr(lib, name, None)
        if probe is None:
            return False
        probe.restype = ctypes.c_int32
        return bool(probe())
    except Exception:
        return False


def _enqueues_launch() -> bool:
    """Whether the loaded launcher hands its launches to torch_npu's queue.

    When it does, ordering comes from the queue itself, so the stream may be
    read through the non-flushing accessor -- which is the whole point: on a
    busy vLLM worker the flushing one waits for the model's pending launches to
    be submitted, and that is ~1 ms per call.
    """

    global _launcher_enqueues
    if _launcher_enqueues is None:
        _launcher_enqueues = _capability(
            "fla_npu_stable_queue_enqueue_available")
    return _launcher_enqueues


def _nowait_stream_fn():
    """torch_npu's non-flushing raw-stream accessor, or None when absent.

    ``_npu_getCurrentRawStream`` drains torch_npu's task queue before handing
    the stream back; this spelling skips that, and is therefore only usable
    when the launch itself is queue-ordered (see _enqueues_launch).
    """

    global _nowait_stream
    if _nowait_stream is None:
        try:
            torch_npu = _modules()[1]
            if not torch_npu:
                raise AttributeError("torch_npu is not importable")
            _nowait_stream = getattr(torch_npu._C,
                                     "_npu_getCurrentRawStreamNoWait")
        except Exception:
            _nowait_stream = False
    return _nowait_stream or None


def _launcher_lib():
    """The loaded launcher as a ctypes handle, or None when there is none.

    Cached: the readback below is only used by the multi-stream regression, but
    re-opening the library on every call would dwarf what it measures.
    """

    global _lib_handle
    if _lib_handle is None:
        try:
            import ctypes

            load()
            _lib_handle = ctypes.CDLL(_loaded_path)
        except Exception:
            _lib_handle = False
    return _lib_handle or None


def _barrier_stream_fn():
    """torch_npu's raw-stream accessor, or None when it is not reachable.

    This is the spelling that drains torch_npu's task queue before it hands the
    stream over -- the one a *direct* submission has to use, because it is what
    keeps the launch behind everything the host enqueued before it.
    """

    global _raw_stream_fn
    if _raw_stream_fn is None:
        try:
            torch_npu = _modules()[1]
            if not torch_npu:
                raise AttributeError("torch_npu is not importable")
            _raw_stream_fn = getattr(torch_npu._C, "_npu_getCurrentRawStream")
        except Exception:
            _raw_stream_fn = False  # look the slow way from now on
    return _raw_stream_fn or None


def _nowait_allowed() -> bool:
    """Whether the stream may be read without draining the task queue.

    Only a queue-ordered launch may skip that drain (see _current_stream_ptr).
    ``FLA_NPU_STABLE_STREAM=accessor`` (or the older ``python`` and
    ``python-tensor``) is the field escape hatch that turns the skip off:
    slower on a busy worker, but it puts the draining accessor back on the
    path.  Read once, because it decides what every later call passes in its
    ``stream`` slot.
    """

    global _nowait_ok
    if _nowait_ok is None:
        requested = (os.environ.get("FLA_NPU_STABLE_STREAM")
                     or "").strip().lower()
        if requested in _NOWAIT_STREAM_VALUES:
            _nowait_ok = True
        elif requested in _BARRIER_STREAM_VALUES:
            _nowait_ok = False
        else:
            print(f"fla_npu: unknown FLA_NPU_STABLE_STREAM={requested!r}; "
                  "reading the stream without draining the task queue",
                  file=sys.stderr)
            _nowait_ok = True
    return _nowait_ok


def _last_launch_stream() -> int | None:
    """The stream the launcher used for the last call on this thread.

    ``None`` when no launcher is loaded or it predates the readback symbol.  The
    value is thread-local on the C++ side, so it answers the only question that
    matters under vLLM: did *this* worker's call go to *this* worker's stream.
    """

    lib = _launcher_lib()
    if lib is None:
        return None
    try:
        readback = lib.fla_npu_stable_last_launch_stream
    except AttributeError:
        return None
    import ctypes

    readback.restype = ctypes.c_int64
    return int(readback())


def _current_stream_ptr() -> int:
    """The launcher's ``stream`` argument (never a cached stream pointer).

    Read on every call: a process-global stream pointer is what sent kernels to
    another thread's stream in the vLLM run.

    Which accessor is legal depends on how the launcher submits.  A queued
    launch is ordered by torch_npu's task queue, so its stream may come from the
    non-flushing accessor -- the pairing torch_npu documents for a queue
    dispatch, and the one its own inductor codegen uses.  The other accessor
    drains the queue first, which is what a direct submission needs and what
    costs ~1 ms per call on a busy vLLM worker, against ~2 us for the plain
    read.  The launcher, not this file, decides which one is used.
    """

    torch = _modules()[0]
    device = torch.npu.current_device()
    if _enqueues_launch() and _nowait_allowed():
        nowait = _nowait_stream_fn()
        if nowait is not None:
            return int(nowait(device))
    barrier = _barrier_stream_fn()
    if barrier is not None:
        return int(barrier(device))
    return int(torch.npu.current_stream().npu_stream)


# --- the in-place contract, applied in the wrapper's own frame --------------
#
# `fla_npu.ops.ascendc` used to add a second Python wrapper around the operators
# that write a state argument in place, to refuse a state that requires grad and
# to bump its version counter afterwards.  That wrapper is two frames, a
# resolved-mutation plan and a rebuilt tensor list on every call, and the host
# bench charges ~8us per call for it on a decode path that walks these wrappers
# some thirty times a step.  The four hot operators therefore apply the contract
# in their own body and the dispatch layer skips its wrapper for them --
# `_fla_npu_inplace_contract` is the marker it reads (see
# __init__._get_direct_op).  Which arguments are mutable is still declared once,
# in __init__.MUTATED_ARGUMENTS: that table is what the generic wrappers and
# tests/.../regression_mutation_contract.py read.


def _increment_version():
    """The cheapest version-counter bump this torch exposes, resolved once.

    ``torch.autograd.graph.increment_version`` only normalises its argument and
    forwards to ``torch._C._increment_version``; the public entry point costs
    about twice as much per call (measured on 2.10 in the container), and the
    wrappers below run once per layer per decode step.  The public name stays as
    the fallback for a build that does not expose the private callable.
    """

    global _INCREMENT_VERSION
    if _INCREMENT_VERSION is None:
        torch = _modules()[0]
        _INCREMENT_VERSION = (getattr(torch._C, "_increment_version", None)
                              or torch.autograd.graph.increment_version)
    return _INCREMENT_VERSION


def _refuse_grad_state(name: str, state) -> None:
    """Raise the same error the generic mutation wrapper raises."""

    if state is not None and state.requires_grad:
        raise RuntimeError(
            f"{name} mutates state tensors in place. Mutable state tensors "
            "must not require gradients; use a functional state API for "
            "training.")


def _bump_state(state) -> None:
    """Bump a state argument's version counter after it was written in place."""

    if state is not None:
        _increment_version()((state,))


# --- hot-path globals -------------------------------------------------------
#
# The four operators a decode step walks (recurrent GDN/KDA, conv1d fn/update)
# are written without helper calls further down.  Inside the enqueue loop one
# Python call in the wrapper costs ~0.7us of host time -- several times what the
# same call costs in a tight loop, see probes/wrapper_ablation.py -- so every
# statement that can be resolved once is resolved once here.
#
# The stream slot is *not* cached here: `_current_stream_ptr` is asked on every
# call (it answers with the launcher's sentinel when the launcher resolves the
# stream itself), which is the property tests/stable_abi's stream interleaving
# regression spies on -- caching a stream pointer is what corrupted the vLLM run
# earlier.
#
# `_INC_VERSION` is the resolved version-counter bump callable.
_INC_VERSION = None


def _init_hot() -> None:
    """Resolve `_INC_VERSION`; `load` calls this so the hot bodies only read."""

    global _INC_VERSION
    if _INC_VERSION is None:
        _INC_VERSION = _increment_version()


def _modules():
    """(torch, torch_npu) once imported; kept out of the per-call path."""

    global _torch, _torch_npu
    if _torch is None:
        import torch as _t

        _torch = _t
    if _torch_npu is None:
        try:
            import torch_npu as _tn

            _torch_npu = _tn
        except Exception:
            _torch_npu = False
    return _torch, _torch_npu


def load() -> None:
    """dlopen the stable library through torch (no-op when already loaded)."""

    global _loaded_path
    # Hot path: once a library is loaded, re-resolving it means an environment
    # lookup plus a filesystem stat on every single operator call (~47us
    # measured).  Only an explicitly different FLA_NPU_STABLE_LIB re-resolves.
    if _loaded_path is not None:
        requested = os.environ.get(_LIB_ENV)
        if not requested or requested == _loaded_path:
            return
    from ..._backend_policy import validate_backend_environment

    validate_backend_environment()
    _init_hot()
    path = _lib_path()
    if _loaded_path == path:
        return
    torch = _modules()[0]
    try:
        torch.ops.load_library(path)
    except Exception as exc:  # symbol resolution happens here, not at dlopen
        # The launcher resolves aoti_torch_* at load; a missing one otherwise
        # surfaces as a bare "undefined symbol" a long way from the cause.
        raise RuntimeError(
            f"fla_npu: cannot load the Stable-ABI launcher {path} against "
            f"torch {torch.__version__}. {_load_failure_hint(path, exc)} "
            f"Original error: {exc}") from exc
    _check_build_stamp(path)
    _check_overlay_order_capability(path)
    _register_launcher(path)
    _loaded_path = path


def _register_launcher(path):
    import ctypes
    from . import _stable_hash
    context = _layer_context()
    if getattr(_stable_hash, "LAYER_PROTOCOL", 0) != 1:
        if context:
            raise RuntimeError("Wheel layers require a launcher with explicit registration support")
        return
    library = ctypes.CDLL(path)
    register = getattr(library, "fla_npu_stable_register", None)
    if register is None:
        raise RuntimeError("Launcher declares layer protocol but has no registration entry")
    register.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    register.restype = ctypes.c_char_p
    namespace = context["namespace"] if context else "fla_npu_stable"
    paths = (os.pathsep.join(context["libraries"]) if context else
             os.environ.get("FLA_NPU_OP_API_LIBS") or os.environ.get("FLA_NPU_OP_API_LIB", ""))
    error = register(namespace.encode(), paths.encode())
    if error:
        raise RuntimeError("Stable registration failed: " + error.decode("utf-8", "replace"))


def _check_overlay_order_capability(path: str) -> None:
    """Require ordered symbol lookup from the launcher that was actually loaded.

    This runs after the build stamp check and before any dispatcher op is
    resolved.  Checking the packaged filename would miss FLA_NPU_STABLE_LIB
    overrides; checking binary strings does not prove an implementation exists.
    Root-package import only prepares OPP paths and never loads torch for this
    probe. Changing overlay selection after a successful load requires a fresh
    process, just like changing CANN's OPP registry.
    """

    libraries = [part for part in os.environ.get("FLA_NPU_OP_API_LIBS", "").split(
        os.pathsep) if part]
    if len(libraries) < 2:
        return
    try:
        import ctypes

        library = ctypes.CDLL(path)
        probe = library.fla_npu_stable_overlay_order_version
        probe.argtypes = []
        probe.restype = ctypes.c_int32
        version = int(probe())
        if version < 1:
            raise ValueError(f"ordered overlay lookup version is {version}; need >= 1")
    except Exception as exc:
        raise RuntimeError(
            f"fla_npu: Stable-ABI launcher {path} cannot verify ordered overlay "
            "lookup (fla_npu_stable_overlay_order_version >= 1 is required). "
            "Refusing to mix base host entries with overlay tiling/kernel artifacts. "
            "Install a matching wheel/launcher with overlay support, or recover "
            "without loading vendor code using python -m fla_npu_opp_manage "
            "--status / --remove-overlay --overlay-name <name>, then start a "
            f"new process. Original error: {exc}"
        ) from exc


def _load_failure_hint(path: str, exc: Exception) -> str:
    """Name the missing runtime symbol instead of blaming the torch floor.

    A launcher built against a torch newer than its declared floor fails with
    "undefined symbol: <aoti_torch_...>", which is a different problem from an
    old runtime: the fix is to rebuild, not to upgrade torch.
    """

    marker = "undefined symbol: "
    detail = str(exc)
    if marker in detail:
        symbol = detail.split(marker, 1)[1].split()[0].strip("'\"")
        return (
            f"The runtime symbol {symbol!r} does not exist in this torch, so "
            f"this launcher was built against a newer one than the "
            f">= {_MIN_TORCH} it declares; rebuild it with "
            f"`python csrc/build_stable.py --out {path} --no-debug-probe`.")
    return (
        f"It needs torch >= {_MIN_TORCH} (the aoti_torch_* runtime symbols it "
        f"resolves were added over 2.7.x).")


def _check_build_stamp(path: str) -> None:
    """Require a launcher built from the adapter sources shipped in this wheel."""

    try:
        from . import _stable_hash

        expected = _stable_hash.SOURCE_HASH
        if not expected or expected == "unknown":
            raise ValueError("empty or unknown SOURCE_HASH")
    except Exception as exc:
        raise RuntimeError(
            "This fla_npu package has no valid Stable-ABI build stamp. "
            "Install a complete wheel or rebuild its launcher."
        ) from exc
    try:
        import ctypes

        lib = ctypes.CDLL(path)
        lib.fla_npu_stable_source_hash.restype = ctypes.c_char_p
        actual = lib.fla_npu_stable_source_hash().decode("utf-8", "replace")
    except Exception as exc:
        raise RuntimeError(
            f"The Stable-ABI launcher {path} cannot report its build stamp. "
            "Install a complete matching wheel or rebuild the launcher."
        ) from exc
    if actual == expected:
        return
    raise RuntimeError(
        f"{path} was built from different adapter sources than this package "
        f"(library {actual}, package {expected}). Rebuild the launcher: "
        f"python csrc/build_stable.py --out {path} --no-debug-probe")


def available() -> bool:
    try:
        load()
        import torch

        return hasattr(_dispatcher(), "npu_recurrent_gated_delta_rule")
    except Exception:
        return False


def _op(name: str):
    """Cached torch.ops handle: the attribute chain is not free per call."""

    op = _OP_CACHE.get(name)
    if op is None:
        load()
        import torch

        try:
            op = getattr(_dispatcher(), name)
        except AttributeError as exc:
            raise RuntimeError(
                f"The loaded Stable-ABI launcher {_loaded_path} does not register "
                f"{name}. Install a complete matching fla_npu wheel."
            ) from exc
        _OP_CACHE[name] = op
    return op


def _bound_op(name: str):
    """Op handle for a hot path: one dict lookup, resolved on the first call.

    ``_op`` is already cached, but it is still a Python call per invocation.
    The hot wrappers below read the cache directly and only fall back to
    ``_op`` (which loads the library) the first time, so the per-call work is
    the dispatch itself plus the stream lookup.
    """

    op = _OP_CACHE.get(name)
    if op is None:
        op = _op(name)
    return op


def stream_probe(device_index: int) -> tuple[int, int]:
    """Return (raw backend stream ptr, stable Stream::id()) for comparison.

    Both values are -3 when the runtime has no stream shims (torch < 2.9), -1
    when no stream handle came back, and -2 when the shim refused to report an
    id.  -3 is informational: every operator still runs through the launcher.
    """

    load()
    import torch

    raw, stream_id = _op("_stream_probe")(int(device_index))
    return int(raw), int(stream_id)


def npu_recurrent_gated_delta_rule(
    query, key, value, state, *, beta, scale=1.0, actual_seq_lengths,
    ssm_state_indices, num_accepted_tokens=None, g=None, gk=None, gv=None,
    use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, A_log=None,
    dt_bias=None, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    state_v_first=True,
):
    """Route every supported call to the fused RecurrentGDN implementation.

    Fusion flags select arithmetic only; disabling them never selects the
    historical kernel. The two ACLNN host ABIs share arch22 on A2/A3.
    """
    result = _op("npu_recurrent_gated_delta_rule")(
        query, key, value, state, beta, actual_seq_lengths, ssm_state_indices,
        num_accepted_tokens, g, gk, gv, A_log, dt_bias, scale,
        use_qk_l2norm_in_kernel, use_gate_in_kernel,
        use_beta_sigmoid_in_kernel, allow_neg_eigval, state_v_first,
        _current_stream_ptr())
    bump = _INC_VERSION
    if bump is None:
        bump = _increment_version()
    bump((state,))
    return result


def npu_recurrent_kda(
    q,
    k,
    v,
    g,
    beta,
    initial_state=None,
    *,
    cu_seqlens=None,
    ssm_state_indices=None,
    A_log=None,
    dt_bias=None,
    num_accepted_tokens=None,
    layout="BSND",
    scale=None,
    output_final_state=False,
    inplace_final_state=True,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    lower_bound=None,
    state_v_first=False,
    out=None,
):
    """Recurrent KDA forward via the Stable-ABI launcher.

    ``layout`` is mapped to an int code (BSND=0, TND=1) because the stable
    argument conversions do not carry strings. Non-inplace calls read the
    input state and return a separate final state when ``output_final_state``
    is true (matching the state pool shape by default, or per-token
    ``[total_tokens, HV, V/K, K/V]`` on A2/A3 when ``ssm_state_indices`` is
    provided). When ``out`` is provided, the kernel writes directly into that
    non-overlapping buffer via the ``npu_recurrent_kda.out`` overload.
    """

    layout_code = _char_code("npu_recurrent_kda", "layout", layout)

    if initial_state is None:
        raise RuntimeError("npu_recurrent_kda: initial_state must not be None")
    if initial_state.requires_grad:
        if inplace_final_state:
            _refuse_grad_state("npu_recurrent_kda", initial_state)
        initial_state = initial_state.detach()
    if out is not None and out.requires_grad:
        _refuse_grad_state("npu_recurrent_kda", out)
    torch = _modules()[0]
    if isinstance(A_log, torch.Tensor) and A_log.dtype != torch.float32:
        A_log = A_log.float()
    if isinstance(dt_bias, torch.Tensor) and dt_bias.dtype != torch.float32:
        dt_bias = dt_bias.float()

    scale_value = (float(k.shape[-1]) ** -0.5) if scale is None else float(scale)
    lower = -5.0 if lower_bound is None else float(lower_bound)
    if scale_value != scale_value or abs(scale_value) == float("inf"):
        raise RuntimeError(f"npu_recurrent_kda: scale must be finite, got {scale_value}")
    if safe_gate and not (-5.0 <= lower < 0.0):
        raise RuntimeError(
            f"npu_recurrent_kda: lower_bound must be finite and in [-5, 0) when safe_gate=True, got {lower}")
    # Hot path, same shape as npu_recurrent_gated_delta_rule above.
    stream = _current_stream_ptr()
    op = _OP_CACHE.get("npu_recurrent_kda")
    if op is None:
        op = _op("npu_recurrent_kda")
    if out is None:
        result_out, final_state = op(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            cu_seqlens,
            ssm_state_indices,
            A_log,
            dt_bias,
            num_accepted_tokens,
            layout_code,
            scale_value,
            bool(output_final_state),
            bool(inplace_final_state),
            bool(use_qk_l2norm_in_kernel),
            bool(use_gate_in_kernel),
            bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval),
            bool(safe_gate),
            lower,
            bool(state_v_first),
            stream,
        )
    else:
        result_out, final_state = op.out(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            cu_seqlens,
            ssm_state_indices,
            A_log,
            dt_bias,
            num_accepted_tokens,
            layout_code,
            scale_value,
            bool(output_final_state),
            bool(inplace_final_state),
            bool(use_qk_l2norm_in_kernel),
            bool(use_gate_in_kernel),
            bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval),
            bool(safe_gate),
            lower,
            bool(state_v_first),
            out,
            stream,
        )
    if inplace_final_state and initial_state is not None:
        bump = _INC_VERSION
        if bump is None:
            bump = _increment_version()
        bump((initial_state, out) if out is not None else (initial_state,))
    elif out is not None:
        bump = _INC_VERSION
        if bump is None:
            bump = _increment_version()
        bump((out,))
    if inplace_final_state and output_final_state:
        final_state = initial_state
    return (out if out is not None else result_out), final_state


# ---------------------------------------------------------------------------
# Generic plumbing for the generated wrappers.
# ---------------------------------------------------------------------------
def _host_ints(values):
    """int[] arguments travel as host int64 tensors (no list support in the
    stable conversions).

    Decode-time calls reuse the same length list over and over (a batch of
    identical sequences), and building a tensor costs ~18us, so the result is
    cached by value.  Only list/tuple inputs are cached: a tensor is passed
    through, and anything else is converted without caching.
    """

    if values is None:
        return None
    import torch

    if not isinstance(values, (list, tuple)):
        return torch.tensor(list(values), dtype=torch.int64, device="cpu")
    key = tuple(values)
    cached = _INT_CACHE.get(key)
    if cached is not None:
        return cached
    tensor = torch.tensor(list(values), dtype=torch.int64, device="cpu")
    if len(_INT_CACHE) >= _INT_CACHE_MAX:
        _INT_CACHE.clear()
    _INT_CACHE[key] = tensor
    return tensor


def _char_code(op_name: str, argument: str, value):
    """Map a string argument to the int code the stable schema carries."""

    table = _ENUM[op_name][argument]
    if value is None:
        return 0
    if not isinstance(value, str):
        return value
    try:
        return table[value]
    except KeyError:
        raise RuntimeError(
            f"{op_name}: {argument} must be one of "
            f"{sorted(table)}, got {value!r}") from None




# ---------------------------------------------------------------------------
# Public wrappers
# ---------------------------------------------------------------------------
#
# Every wrapper here has the same shape: a real signature (so a positional call
# does no argument binding at run time) that maps the public argument names
# onto the adapter's schema and nothing else.  Validation stays with the
# operator: an illegal input either reaches aclnn and comes back as a status,
# or is caught by the C++ adapter.
#
# These wrappers are appended after the generated import so a hand-written one
# always wins, which is what makes migrating an operator a one-file change on
# each side.


def npu_fast_gelu_custom(self):
    """GELU with the operator's own approximation."""

    return _op("npu_fast_gelu_custom")(self, _current_stream_ptr())


def npu_fast_gelu_custom_backward(grad, self):
    """Backward of :func:`npu_fast_gelu_custom`."""

    return _op("npu_fast_gelu_custom_backward")(
        grad, self, _current_stream_ptr())


def npu_kda_gate_cumsum(g, chunk_size, *, A_log=None, dt_bias=None,
                        cu_seqlens=None, use_gate_in_kernel=False,
                        safe_gate=False, lower_bound=None):
    """KDA gate with the log-cumsum folded in.

    The schema can only carry real values, so the optional-argument default
    `lower_bound=-5.0` is applied before entering the dispatcher.
    """

    warnings.warn(
        "fla_npu.ops.ascendc.npu_kda_gate_cumsum is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_kda_fwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_kda_gate_cumsum")(
        g,
        A_log,
        dt_bias,
        _host_ints(cu_seqlens),
        chunk_size,
        False if use_gate_in_kernel is None else bool(use_gate_in_kernel),
        False if safe_gate is None else bool(safe_gate),
        -5.0 if lower_bound is None else float(lower_bound),
        _current_stream_ptr(),
    )


def npu_chunk_kda_bwd_intra(q, k, gk, beta, dAqk, dAkk, dq, dk, db, dg, *,
                            cu_seqlens=None, chunk_indices=None, chunk_size=64,
                            safe_gate=True, layout="BSND"):
    """Safe-gate KDA intra-chunk backward.

    All three layouts go to the kernel: the aclnn entry point takes the layout
    as a string and the kernel reads the tensor as ND, so BSND needs no
    transposed copy. Shape validation remains in the adapter and kernel.
    """

    warnings.warn(
        "fla_npu.ops.ascendc.npu_chunk_kda_bwd_intra is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_kda_bwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    # `safe_gate=False` is reserved but not implemented, and the adapter passes
    # the value straight through, so it has to be refused here as well.
    if not safe_gate:
        raise RuntimeError(
            "npu_chunk_kda_bwd_intra: safe_gate=False is reserved but not "
            "supported in v1.")
    return _op("npu_chunk_kda_bwd_intra")(
        q, k, gk, beta, dAqk, dAkk, dq, dk, db, dg,
        _host_ints(cu_seqlens),
        _host_ints(chunk_indices),
        chunk_size,
        safe_gate,
        _char_code("npu_chunk_kda_bwd_intra", "layout", str(layout)),
        _current_stream_ptr(),
    )


def npu_chunk_bwd_dv_local(q, k, d_o, g, scale, chunk_size, *, g_gamma=None,
                           A=None, cu_seqlens=None, chunk_indices=None):
    """Local dv contribution of the chunked GDN backward."""

    warnings.warn(
        "fla_npu.ops.ascendc.npu_chunk_bwd_dv_local is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_bwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_chunk_bwd_dv_local")(
        q, k, d_o, g, g_gamma, A,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        scale, chunk_size, _current_stream_ptr(),
    )


def npu_pre_process_bwd_kernel_merged(q, k, w, d_o, dv, scale, chunk_size, *,
                                     g=None, gk=None, cu_seqlens=None):
    """CP backward state preprocess: ``dhm = [E_r | P_r]`` (FP32 ``[Hv, K, V+K]``).

    The launcher only allocates the output: ``q``/``k`` are ``[B, Hk, T, K]``,
    ``w`` is ``[B, Hv, T, K]``, ``d_o``/``dv`` are ``[B, Hv, T, V]``, and ``g``
    (``[B, Hv, T]``) / ``gk`` (``[B, Hv, T, K]``) are the two mutually exclusive
    gate forms; ``cu_seqlens`` carries the single packed segment.
    """

    return _op("npu_pre_process_bwd_kernel_merged")(
        q, k, w, d_o, dv, g, gk, _host_ints(cu_seqlens),
        float(scale), int(chunk_size), _current_stream_ptr(),
    )


def npu_chunk_local_cumsum(g, chunk_size, *, cu_seqlens=None,
                           chunk_indices_out=None, reverse=False, scale=1.0,
                           head_first=True, output_dtype="float32"):
    """Per-chunk cumulative sum of ``g``."""

    warnings.warn(
        "fla_npu.ops.ascendc.npu_chunk_local_cumsum is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_fwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_chunk_local_cumsum")(
        g,
        _host_ints(cu_seqlens),
        _host_ints(chunk_indices_out),
        chunk_size,
        reverse,
        scale,
        head_first,
        _char_code("npu_chunk_local_cumsum", "output_dtype", output_dtype),
        _current_stream_ptr(),
    )


def npu_chunk_scaled_dot_kkt(k, g, beta, *, cu_seqlens=None,
                             chunk_indices=None, chunk_size=64):
    """Chunked scaled dot product used to build the WY representation."""

    warnings.warn(
        "fla_npu.ops.ascendc.npu_chunk_scaled_dot_kkt is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_fwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    from ._chunk_scaled_dot_kkt_contract import validate as _validate_chunk_scaled_dot_kkt

    _validate_chunk_scaled_dot_kkt(k, g, beta, cu_seqlens, chunk_indices, chunk_size)

    return _op("npu_chunk_scaled_dot_kkt")(
        k, g, beta,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        chunk_size, _current_stream_ptr(),
    )


def npu_chunk_bwd_dqkwg(q, k, v, g, h, dox, dh, dv, chunk_size, *,
                        cu_seqlens=None, chunk_indices=None, w=None,
                        g_gamma=None, scale=None, use_exp2=None,
                        transpose_state_layout=None):
    """dq / dk / dw / dg of one chunk.

    The three trailing flags are optional in the published signature. Convert
    None to ``scale=1.0`` and ``False`` before passing a value to a scalar slot.
    """

    warnings.warn(
        "fla_npu.ops.ascendc.npu_chunk_bwd_dqkwg is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_bwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_chunk_bwd_dqkwg")(
        q, k, v, g, h, dox, dh, dv,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        w, g_gamma,
        1.0 if scale is None else float(scale),
        chunk_size,
        False if use_exp2 is None else bool(use_exp2),
        False if transpose_state_layout is None
        else bool(transpose_state_layout),
        _current_stream_ptr(),
    )


def npu_prepare_wy_repr_bwd_da(k, v, beta, A, dw, du, g, *, chunk_size,
                               cu_seqlens=None, chunk_indices=None):
    """dA only, for backends that already have the other gradients."""

    warnings.warn(
        "fla_npu.ops.ascendc.npu_prepare_wy_repr_bwd_da is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_bwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_prepare_wy_repr_bwd_da")(
        k, v, beta, A, dw, du, g,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        chunk_size, _current_stream_ptr(),
    )


def npu_prepare_wy_repr_bwd_full(k, v, beta, A, dA, dw, du, g, chunk_size, *,
                                 cu_seqlens=None, chunk_indices=None):
    """dk / dv / dbeta / dg, taking dA as an input."""

    warnings.warn(
        "fla_npu.ops.ascendc.npu_prepare_wy_repr_bwd_full is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_bwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_prepare_wy_repr_bwd_full")(
        k, v, beta, A, dA, dw, du, g,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        chunk_size, _current_stream_ptr(),
    )


def npu_prepare_wy_repr_bwd(k, v, beta, A, dw, du, g, chunk_size, *,
                            cu_seqlens=None, chunk_indices=None):
    """dk / dv / dbeta / dg; produces dA internally."""

    warnings.warn(
        "fla_npu.ops.ascendc.npu_prepare_wy_repr_bwd is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_bwd instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_prepare_wy_repr_bwd")(
        k, v, beta, A, dw, du, g,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        chunk_size, _current_stream_ptr(),
    )


def npu_recompute_w_u_fwd(k, v, beta, A, chunk_size, *, g=None, gk=None,
                          cu_seqlens=None, chunk_indices=None):
    """Recompute w and u for the backward pass."""

    warnings.warn(
        "fla_npu.ops.ascendc.npu_recompute_w_u_fwd is a deprecated API "
        "and will be removed on January 15, 2027 (v26.12.0). Use the fused "
        "npu_chunk_gated_delta_rule_fwd / npu_chunk_gated_delta_rule_bwd "
        "instead.",
        FutureWarning,
        stacklevel=4,
    )

    return _op("npu_recompute_w_u_fwd")(
        k, v, beta, A, g, gk,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        chunk_size, _current_stream_ptr(),
    )


def npu_causal_conv1d_bwd(x, y, weight, dy, initial_state=None, dht=None, *,
                          query_start_loc=None, activation=0,
                          input_layout="BSND"):
    """dx / dweight / dbias / d(initial_state) of the causal conv1d.

    ``input_layout`` selects whether the state gradient carries one row per
    batch entry or one per segment, which the adapter derives from the layout
    name and the query_start_loc values.
    """

    return _op("npu_causal_conv1d_bwd")(
        x, y, weight, dy, initial_state, dht,
        _host_ints(query_start_loc),
        activation,
        _char_code("npu_causal_conv1d_bwd", "input_layout", str(input_layout)),
        _current_stream_ptr(),
    )


def npu_chunk_fwd_o(q, k, v, h, scale, *, g=None, g_gamma=None,
                    cu_seqlens=None, chunk_indices=None, chunk_size=None,
                    transpose_state_layout=False, use_exp2=False,
                    output_layout="BNSD"):
    """Output of one chunked attention pass.

    ``g_gamma`` is part of the published signature and ignored. ``chunk_size``
    defaults to 64 and ``use_exp2`` to False.
    """

    return _op("npu_chunk_fwd_o")(
        q, k, v, h, g,
        _host_ints(cu_seqlens),
        _host_ints(chunk_indices),
        scale,
        64 if chunk_size is None else chunk_size,
        False if use_exp2 is None else bool(use_exp2),
        bool(transpose_state_layout),
        _char_code("npu_chunk_fwd_o", "output_layout", output_layout),
        _current_stream_ptr(),
    )


def npu_chunk_gdn_bwd_intra(q, k, v, g, beta, A, d_o, scale, chunk_size, *,
                            cu_seqlens=None, chunk_indices=None, use_exp2=True):
    """dq / dk / dv of one chunk."""

    return _op("npu_chunk_gdn_bwd_intra")(
        q, k, v, g, beta, A, d_o,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        scale, chunk_size, use_exp2, _current_stream_ptr(),
    )


# ---------------------------------------------------------------------------
# conv1d family
# ---------------------------------------------------------------------------
#
# One aclnn entry point, three published entry points; the run mode is baked
# into which adapter is called rather than travelling as an argument.  What
# stays here is the part the adapter cannot express: refusing the scheduling
# parameters the operator does not implement and translating the activation
# name.  The conv_state crosses the boundary as the descriptor's own view --
# strides and storage offset included -- and what the operator does with that
# view is the operator's business, not the adapter's.

_PAD_SLOT_ID = -1
_NULL_BLOCK_ID = 0
# Sentinel passed to the operator to disable null-block filtering.
_DISABLED_NULL_BLOCK_ID = -1
_CONV1D_ACTIVATION_CODES = {"none": 0, "silu": 1, "swish": 2}


def _conv1d_activation_code(activation):
    code = _CONV1D_ACTIVATION_CODES.get(
        "none" if activation is None else str(activation))
    if code is None:
        raise ValueError(
            f"activation must be None, 'silu', or 'swish', got {activation!r}")
    return code


def _reject_conv1d_scheduling(**values):
    """The operator implements neither block-cache nor APC scheduling."""

    enabled = [name for name, value in values.items() if value is not None]
    if enabled:
        raise NotImplementedError(
            "CausalConv1d APC/block-cache scheduling is not supported by the "
            "Ascend operator: " + ", ".join(enabled))


def npu_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    pad_slot_id: int = _PAD_SLOT_ID,
    null_block_id: int | None = _NULL_BLOCK_ID,
    block_idx_first_scheduled_token: torch.Tensor | None = None,
    block_idx_last_scheduled_token: torch.Tensor | None = None,
    initial_state_idx: torch.Tensor | None = None,
    num_computed_tokens: torch.Tensor | None = None,
    block_size_to_align: int = 0,
    metadata: object | None = None,
    validate_data: bool = False,
    *,
    query_start_loc_cpu: torch.Tensor | Sequence[int] | None = None,
    cache_indices_cpu: torch.Tensor | Sequence[int] | None = None,
    has_initial_state_cpu: torch.Tensor | Sequence[int] | None = None,
    head_num: int = 0,
) -> torch.Tensor:
    """Prefill: convolve ``x`` and roll its tail into ``conv_states``."""

    if (block_idx_first_scheduled_token is not None
            or block_idx_last_scheduled_token is not None
            or initial_state_idx is not None
            or num_computed_tokens is not None
            or metadata is not None):
        _reject_conv1d_scheduling(
            block_idx_first_scheduled_token=block_idx_first_scheduled_token,
            block_idx_last_scheduled_token=block_idx_last_scheduled_token,
            initial_state_idx=initial_state_idx,
            num_computed_tokens=num_computed_tokens, metadata=metadata)
    if block_size_to_align not in (0, None):
        raise NotImplementedError(
            "CausalConv1d block_size_to_align is not supported by the Ascend "
            "operator")
    # Hot path, same shape as the decode wrappers: resolve what can be resolved
    # once and call no helper on the way in.  See the note above `_INC_VERSION`.
    if conv_states is not None and conv_states.requires_grad:
        _refuse_grad_state("npu_causal_conv1d_fn", conv_states)
    code = _CONV1D_ACTIVATION_CODES.get(
        "none" if activation is None else str(activation))
    if code is None:
        code = _conv1d_activation_code(activation)
    stream = _current_stream_ptr()
    op = _OP_CACHE.get("npu_causal_conv1d_fn")
    if op is None:
        op = _op("npu_causal_conv1d_fn")
    result = op(
        x, weight, bias, conv_states,
        query_start_loc, cache_indices, has_initial_state,
        None if query_start_loc_cpu is None else _host_ints(
            query_start_loc_cpu),
        None if cache_indices_cpu is None else _host_ints(cache_indices_cpu),
        None if has_initial_state_cpu is None else _host_ints(
            has_initial_state_cpu),
        code,
        _PAD_SLOT_ID if pad_slot_id is None else pad_slot_id,
        _DISABLED_NULL_BLOCK_ID if null_block_id is None else null_block_id,
        head_num, stream,
    )
    if conv_states is not None:
        bump = _INC_VERSION
        if bump is None:
            bump = _increment_version()
        bump((conv_states,))
    return result


def npu_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = -1,
    null_block_id: int | None = _NULL_BLOCK_ID,
    block_idx_last_scheduled_token: torch.Tensor | None = None,
    initial_state_idx: torch.Tensor | None = None,
    validate_data: bool = False,
    out: torch.Tensor | None = None,
    *,
    conv_state_indices_cpu: torch.Tensor | Sequence[int] | None = None,
    num_accepted_tokens_cpu: torch.Tensor | Sequence[int] | None = None,
    query_start_loc_cpu: torch.Tensor | Sequence[int] | None = None,
) -> torch.Tensor:
    """Decode: one token per sequence, mutating ``conv_state`` in place."""

    if (block_idx_last_scheduled_token is not None
            or initial_state_idx is not None):
        _reject_conv1d_scheduling(
            block_idx_last_scheduled_token=block_idx_last_scheduled_token,
            initial_state_idx=initial_state_idx)
    if conv_state is not None and conv_state.requires_grad:
        _refuse_grad_state("npu_causal_conv1d_update", conv_state)
    code = _CONV1D_ACTIVATION_CODES.get(
        "none" if activation is None else str(activation))
    if code is None:
        code = _conv1d_activation_code(activation)
    stream = _current_stream_ptr()
    op = _OP_CACHE.get("npu_causal_conv1d_update")
    if op is None:
        op = _op("npu_causal_conv1d_update")
    result = op(
        x, conv_state, weight, bias, code,
        conv_state_indices, num_accepted_tokens, query_start_loc,
        max_query_len,
        _DISABLED_NULL_BLOCK_ID if null_block_id is None else null_block_id,
        None if conv_state_indices_cpu is None else _host_ints(
            conv_state_indices_cpu),
        None if num_accepted_tokens_cpu is None else _host_ints(
            num_accepted_tokens_cpu),
        None if query_start_loc_cpu is None else _host_ints(
            query_start_loc_cpu),
        out, stream,
    )
    if conv_state is not None:
        bump = _INC_VERSION
        if bump is None:
            bump = _increment_version()
        bump((conv_state,))
    if out is not None:
        # The operator wrote into the caller's buffer: it is the result, and the
        # copy the reference needs (aclnn always allocates its own output) is
        # exactly what this path avoids.
        return out
    x.copy_(result)
    return x


def npu_causal_conv1d(x, weight, bias=None, conv_states=None, *,
                      query_start_loc=None, cache_indices=None,
                      initial_state_mode=None, num_accepted_tokens=None,
                      activation_mode=0, pad_slot_id=-1, run_mode=0,
                      head_num=0):
    """Deprecated host-metadata compatibility interface."""

    import warnings

    warnings.warn(
        "fla_npu.ops.ascendc.npu_causal_conv1d is a deprecated compatibility "
        "API and will be removed on January 15, 2027 (v26.12.0). Use causal_conv1d_fn or "
        "causal_conv1d_update instead.",
        FutureWarning,
        stacklevel=4,
    )
    activation_mode = int(activation_mode)
    if activation_mode not in (0, 1):
        raise ValueError(
            f"activation_mode only supports 0/1, got {activation_mode}")
    result = _op("npu_causal_conv1d")(
        x, weight, bias, conv_states,
        _host_ints(query_start_loc), _host_ints(cache_indices),
        _host_ints(initial_state_mode), _host_ints(num_accepted_tokens),
        _CONV1D_ACTIVATION_CODES["silu" if activation_mode == 1 else "none"],
        pad_slot_id, run_mode, head_num, _current_stream_ptr(),
    )
    return result


# ---------------------------------------------------------------------------
# chunked forward-h and backward-dhu
# ---------------------------------------------------------------------------


def _normalize_chunk_metadata(cu_seqlens, chunk_indices):
    """Make tensor metadata safe for Python truth tests and chunk generation.

    Match the GDN prepare convention: copy device metadata to the host once,
    then use plain integers. Keep None and list/tuple inputs unchanged.
    """
    if cu_seqlens is not None and hasattr(cu_seqlens, "detach"):
        cu_seqlens = [int(x) for x in cu_seqlens.detach().cpu().reshape(-1).tolist()]
    if chunk_indices is not None and hasattr(chunk_indices, "detach"):
        chunk_indices = [int(x) for x in chunk_indices.detach().cpu().reshape(-1).tolist()]
    return cu_seqlens, chunk_indices


def _canonical_chunk_indices(cu_seqlens, chunk_size):
    """Fill in the chunk_indices a varlen caller left out.

    The operator takes both forms; deriving the canonical sequence-major list
    here keeps the call shape the reference accepts without the caller having to
    build it.
    """

    indices = []
    for seq in range(len(cu_seqlens) - 1):
        length = cu_seqlens[seq + 1] - cu_seqlens[seq]
        for local in range((length + chunk_size - 1) // chunk_size):
            indices.extend((seq, local))
    return indices


def _compact_gdn_packed_fp16(q, cu_seqlens, chunk_indices, chunk_size):
    """Drop empty sequences without moving tokens and return their state mapping."""
    if cu_seqlens is None or q.device.type != "npu" or q.dtype != _modules()[0].float16:
        return cu_seqlens, chunk_indices, None, 0
    offsets, _ = _normalize_chunk_metadata(cu_seqlens, None)
    if not any(start == end for start, end in zip(offsets, offsets[1:])):
        return offsets, chunk_indices, None, 0
    torch = _modules()[0]
    if not str(torch.npu.get_device_name(q.device)).startswith(
            ("Ascend910B", "Ascend910C", "Ascend910_93")):
        return offsets, chunk_indices, None, 0

    if not offsets or offsets[0] != 0 or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("GDN packed offsets must start at zero and be nondecreasing.")
    live = [i for i, (a, b) in enumerate(zip(offsets, offsets[1:])) if a < b]
    if not live:
        raise ValueError("FP16 C64 GDN packed input requires at least one non-empty sequence.")
    if chunk_indices is not None:
        _, entries = _normalize_chunk_metadata(None, chunk_indices)
        if list(entries) != _canonical_chunk_indices(offsets, chunk_size):
            raise ValueError("FP16 C64 GDN packed input requires canonical chunk indices with empty sequences.")
    compact = [0, *(offsets[i + 1] for i in live)]
    indices = torch.tensor(live, device=q.device, dtype=torch.int64)
    return compact, _canonical_chunk_indices(compact, chunk_size), indices, len(offsets) - 1


def _select_gdn_packed_state(state, live, sequence_count):
    if state is None:
        return None
    if state.ndim != 4 or state.shape[0] != sequence_count:
        raise ValueError("GDN packed state must have one row per original sequence.")
    return state.index_select(0, live)


def _restore_gdn_packed_state(state, empty_values, live, sequence_count):
    if state is None or live is None:
        return state
    if empty_values is None:
        result = state.new_zeros((sequence_count, *state.shape[1:]))
    else:
        result = empty_values.to(state.dtype).clone()
    return result.index_copy_(0, live, state)


def npu_chunk_fwd_h(k, w, u, *, g=None, gk=None, initial_state=None,
                    output_final_state=False, chunk_size=64,
                    save_new_value=True, cu_seqlens=None, chunk_indices=None,
                    use_exp2=False, state_v_first=False):
    """Chunk-local states h, the recomputed v, and optionally the final state."""

    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    return _op("npu_chunk_fwd_h")(
        k, w, u, g, gk, initial_state,
        output_final_state, chunk_size, save_new_value,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        use_exp2, state_v_first, _current_stream_ptr(),
    )


def npu_chunk_gated_delta_rule_fwd_h(k, w, u, g=None, *, gk=None,
                                     initial_state=None,
                                     output_final_state=False, chunk_size=None,
                                     cu_seqlens=None, chunk_indices=None,
                                     state_v_first=False):
    """chunk_fwd_h without the GDN recompute flags."""

    chunk_size = 64 if chunk_size is None else chunk_size
    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    return _op("npu_chunk_gated_delta_rule_fwd_h")(
        k, w, u, g, gk, initial_state,
        output_final_state, chunk_size,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        state_v_first, _current_stream_ptr(),
    )


def npu_chunk_gated_delta_rule_bwd_dhu(
        q, k, w, d_o, dv, scale, chunk_size, *, g=None, gK=None, h0=None,
        dht=None, cu_seqlens=None, chunk_indices=None, use_exp2=False,
        transpose_state_layout=False):
    """dh / dh0 / dv, where dh0 is only produced when h0 was supplied."""

    return _op("npu_chunk_gated_delta_rule_bwd_dhu")(
        q, k, w, d_o, dv, g, gK, h0, dht,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        scale, chunk_size, use_exp2, transpose_state_layout,
        _current_stream_ptr(),
    )


# ---------------------------------------------------------------------------
# kda backward recompute
# ---------------------------------------------------------------------------


def npu_chunk_kda_bwd_recompute(q, k, v, g, beta, a, chunk_size, *,
                                A_log=None, dt_bias=None, cu_seqlens=None,
                                chunk_indices=None, use_gate_in_kernel=True,
                                use_exp2=True, lower_bound=-5.0,
                                input_layout="BNSD"):
    """Recompute the KDA saved tensors (`gk`, `w`, `u`, `qg`, `kg`).

    The declared order starts with the gate cumsum because that is the tensor
    the caller almost always wants; aclnn takes the recomputed tensors first,
    so the adapter reorders the results before returning them.
    """

    from ._kda_policy import _validate_kda_recompute_layout

    _validate_kda_recompute_layout(input_layout)
    return _op("npu_chunk_kda_bwd_recompute")(
        q, k, v, g, beta, a, A_log, dt_bias,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        chunk_size,
        True if use_exp2 is None else bool(use_exp2),
        -5.0 if lower_bound is None else float(lower_bound),
        _char_code("npu_chunk_kda_bwd_recompute", "input_layout", input_layout),
        bool(use_gate_in_kernel),
        _current_stream_ptr(),
    )


def _validate_kda_empty_metadata(cu_seqlens, chunk_indices, *, device=None, tensors=()):
    """Retain T0 dtype/rank/device checks lost by value/ACL conversion."""
    import operator
    import torch
    for name, value in tensors:
        if value is not None and (not isinstance(value, torch.Tensor) or value.device != device):
            raise ValueError(f"{name} must be a tensor on the same device as q")
    for name, value in (("cu_seqlens", cu_seqlens), ("chunk_indices", chunk_indices)):
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            shape_ok = value.ndim == 1 or (
                name == "chunk_indices" and value.ndim == 2 and value.shape[1] == 2)
            if value.dtype not in (torch.int32, torch.int64) or not shape_ok:
                raise ValueError(f"{name} requires integer metadata with canonical rank")
        else:
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{name} must be an integer tensor or list/tuple")
            try:
                for item in value:
                    if isinstance(item, bool):
                        raise TypeError("boolean metadata")
                    operator.index(item)
            except TypeError as exc:
                raise ValueError(f"{name} must contain integers") from exc


def _kda_forward_cpu_offsets(q, cu_seqlens, cu_seqlens_cpu, layout, initial_state):
    """Use caller-owned eager host metadata without reading device offsets.

    As in upstream prepare_chunk_indices, the caller is responsible for device
    values matching the CPU copy. Shape and any already-host values are checked
    here; comparing device values would defeat this API's no-D2H contract.
    """
    if cu_seqlens_cpu is None:
        return cu_seqlens
    import operator
    import torch

    def host_values(value, name):
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu" or value.ndim != 1 or value.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"{name} must be a one-dimensional CPU int32/int64 tensor or integer sequence")
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{name} must be a CPU tensor or integer list/tuple")
        try:
            if any(isinstance(x, bool) for x in value):
                raise TypeError("boolean offset")
            return [operator.index(x) for x in value]
        except TypeError as exc:
            raise ValueError(f"{name} must contain integers") from exc

    if cu_seqlens is None:
        raise ValueError("cu_seqlens_cpu requires cu_seqlens")
    values = host_values(cu_seqlens_cpu, "cu_seqlens_cpu")
    if isinstance(cu_seqlens, torch.Tensor):
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64) or cu_seqlens.numel() != len(values):
            raise ValueError("cu_seqlens and cu_seqlens_cpu must have matching one-dimensional integer shapes")
        if any(x < torch.iinfo(cu_seqlens.dtype).min or x > torch.iinfo(cu_seqlens.dtype).max for x in values):
            raise ValueError("cu_seqlens_cpu values exceed the device offsets dtype capacity")
        if cu_seqlens.device.type == "cpu" and host_values(cu_seqlens, "cu_seqlens") != values:
            raise ValueError("CPU cu_seqlens disagrees with cu_seqlens_cpu")
    elif host_values(cu_seqlens, "cu_seqlens") != values:
        raise ValueError("cu_seqlens disagrees with cu_seqlens_cpu")
    if layout in ("TND", "NTD") and q.ndim == 3:
        tokens = int(q.shape[0 if layout == "TND" else 1])
    elif layout in ("BSND", "BNSD") and q.ndim == 4 and q.shape[0] == 1:
        tokens = int(q.shape[1 if layout == "BSND" else 2])
    else:
        raise ValueError("cu_seqlens_cpu requires packed TND/NTD or batch-one BSND/BNSD input")
    if (len(values) < 2 or values[0] != 0 or values[-1] > tokens or
            any(a > b for a, b in zip(values, values[1:]))):
        raise ValueError("cu_seqlens_cpu must be nondecreasing with endpoints 0 and <= the logical token count")
    if initial_state is not None and initial_state.shape[0] != len(values) - 1:
        raise ValueError("initial_state sequence count must match cu_seqlens_cpu")
    return values


def _kda_forward_defaults(q, scale, epsilon, use_exp2, lower_bound):
    """Resolve scalar defaults on logical inputs, before physical padding."""
    s = int(q.shape[-1]) ** -0.5 if scale is None else float(scale)
    eps = 1e-6 if epsilon is None else float(epsilon)
    lb = -5.0 if lower_bound is None else float(lower_bound)
    return (s, eps, True if use_exp2 is None else bool(use_exp2), lb)


def _validate_kda_finite_scalars(scale, lower_bound):
    import math
    if not math.isfinite(scale):
        raise ValueError("npu_chunk_kda_fwd: scale must be finite")
    if not math.isfinite(lower_bound):
        raise ValueError("npu_chunk_kda_fwd: lower_bound must be finite")


def _tensor_byte_span(t):
    import torch
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return None
    item = t.element_size()
    base = t.data_ptr()
    min_off = 0
    max_off = 0
    for sz, st in zip(t.shape, t.stride()):
        delta = (sz - 1) * st
        if delta < 0:
            min_off += delta
        else:
            max_off += delta
    return (t.device, base + min_off * item, base + (max_off + 1) * item)


def _validate_kda_aux_overlap(inputs, aux_outputs):
    aux_spans = []
    for name, tensor in aux_outputs:
        span = _tensor_byte_span(tensor)
        if span is not None:
            aux_spans.append((name, span))
    if not aux_spans:
        return
    in_spans = []
    for name, tensor in inputs:
        span = _tensor_byte_span(tensor)
        if span is not None:
            in_spans.append((name, span))
    for i, (aname, (adev, alo, ahi)) in enumerate(aux_spans):
        for iname, (idev, ilo, ihi) in in_spans:
            if adev == idev and alo < ihi and ilo < ahi:
                raise ValueError(
                    f"npu_chunk_kda_fwd: auxiliary output {aname} must not overlap input {iname}")
        for bname, (bdev, blo, bhi) in aux_spans[i + 1:]:
            if adev == bdev and alo < bhi and blo < ahi:
                raise ValueError(
                    f"npu_chunk_kda_fwd: auxiliary outputs {aname} and {bname} must not overlap")


_KDA_C64_PAD_REUSE_KEY_OUTPUTS = frozenset((2, 5, 7, 8))  # gk, w, qg, kg
_KDA_C64_PAD_REUSE_VALUE_OUTPUTS = frozenset((6, 9))      # u, v_new


def _kda_c64_pad_reuse_eligible(q, k, v, g, beta, scale, *, chunk_size=64, layout="BSND",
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
    import math
    import torch

    if not all(isinstance(x, torch.Tensor) for x in (q, k, v, g, beta)):
        return False
    if q.device.type != "npu":
        return False
    device_name = str(torch.npu.get_device_name(q.device))
    if not any(tag in device_name for tag in ("Ascend910B", "Ascend910C", "Ascend910_93")):
        return False
    if (chunk_size not in (32, 64) or layout not in ("BSND", "TND") or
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
                any(a > b for a, b in zip(cu, cu[1:]))):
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


def _kda_c64_pad_reuse_forward(native_fn, q, k, v, g, beta, scale, chunk_size=64, *, layout="BSND",
            initial_state=None, output_final_state=False, cu_seqlens=None,
            chunk_indices=None, safe_gate=False, lower_bound=None,
            use_gate_in_kernel=False, A_log=None, dt_bias=None,
            disable_recompute=False, return_intermediate_states=False,
            state_v_first=False, epsilon=1e-6,
            use_qk_l2norm_in_kernel=False,
            use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
            use_exp2=True, q_hat_out=None, k_hat_out=None,
            q_rstd_out=None, k_rstd_out=None, beta_eff_out=None):
    """Return the public tuple with logical shapes and caller-owned slots."""
    import torch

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
    if not _kda_c64_pad_reuse_eligible(q, k, v, g, beta, scale, chunk_size=chunk_size, **options):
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
    for index in _KDA_C64_PAD_REUSE_KEY_OUTPUTS:
        result[index] = crop(result[index], kd)
    for index in _KDA_C64_PAD_REUSE_VALUE_OUTPUTS:
        result[index] = crop(result[index], vd)
    result[10] = crop(result[10], kd, vd)
    if q_hat_out is not None:
        q_hat_out.copy_(qhat_physical[..., :kd])
    if k_hat_out is not None:
        k_hat_out.copy_(khat_physical[..., :kd])
    result[-1] = initial_state  # preserve public caller-owned tail slot
    return tuple(result)


_KDA_ARCH22_NATIVE_KV = frozenset({
    (64, 64), (128, 128), (60, 60), (100, 100), (64, 32), (256, 256),
})


def _kda_build_gate_reset_plan(bt_reset, B, T):
    bt_reset_cpu = bt_reset.cpu().tolist()
    cu_list = [0]
    first_seg = []
    last_seg = []
    reset_flat_indices = []
    for b in range(B):
        resets_b = [t for t, flag in enumerate(bt_reset_cpu[b]) if flag]
        for t in resets_b:
            reset_flat_indices.append(b * T + t)
        if resets_b and resets_b[0] == 0:
            starts = resets_b
            has_init = False
        else:
            starts = [0] + resets_b
            has_init = True
        seg_start_idx = len(cu_list) - 1
        for s_idx, st in enumerate(starts):
            en = starts[s_idx + 1] if s_idx + 1 < len(starts) else T
            cu_list.append(b * T + en)
        seg_end_idx = len(cu_list) - 2
        first_seg.append(seg_start_idx if has_init else None)
        last_seg.append(seg_end_idx)
    return dict(
        cu_list=cu_list,
        num_segs=len(cu_list) - 1,
        first_seg=first_seg,
        last_seg=last_seg,
        reset_flat_indices=reset_flat_indices,
    )


def _kda_extract_cu_last(cu_seqlens):
    if cu_seqlens is None:
        return None
    if hasattr(cu_seqlens, "numel"):
        if int(cu_seqlens.numel()) < 2:
            return None
        return int(cu_seqlens[-1].item())
    if len(cu_seqlens) < 2:
        return None
    return int(cu_seqlens[-1])


def _kda_slice_axis(t, axis, length):
    if t is None:
        return None
    slices = [slice(None)] * t.ndim
    slices[axis] = slice(0, length)
    return t[tuple(slices)].contiguous()


def _kda_zero_pad_axis(t, axis, target_len):
    if t is None or int(t.shape[axis]) == target_len:
        return t
    import torch
    shape = list(t.shape)
    shape[axis] = target_len
    out = torch.zeros(shape, dtype=t.dtype, device=t.device)
    slices = [slice(None)] * t.ndim
    slices[axis] = slice(0, int(t.shape[axis]))
    out[tuple(slices)].copy_(t)
    return out


def _kda_pad_dt_bias(dt_bias, hv, kd, target):
    if dt_bias is None or kd == target:
        return dt_bias
    from torch.nn.functional import pad
    if dt_bias.ndim == 2 and dt_bias.shape == (hv, kd):
        return pad(dt_bias, (0, target - kd)).contiguous()
    if dt_bias.numel() == hv * kd:
        return pad(dt_bias.reshape(hv, kd), (0, target - kd)).flatten().contiguous()
    return dt_bias


def _kda_crop_dt_bias(dbias, orig_shape, hv, kd, target):
    if dbias is None or kd == target:
        return dbias
    if dbias.numel() == hv * target:
        return dbias.reshape(hv, target)[..., :kd].contiguous().view(orig_shape)
    return dbias.view(orig_shape)


def _kda_fwd_gate_reset_split(options):
    import torch
    q, k, v, g, beta = options["q"], options["k"], options["v"], options["g"], options["beta"]
    B, T, HK, K = q.shape
    HV, V = int(v.shape[2]), int(v.shape[3])
    reset_mask = torch.isneginf(g)
    bt_reset = reset_mask.any(dim=(-2, -1))
    if not bool((reset_mask == bt_reset.unsqueeze(-1).unsqueeze(-1)).all().item()):
        raise ValueError(
            "npu_chunk_kda_fwd: -inf gate reset must be uniform across heads and K channels per token"
        )
    plan = _kda_build_gate_reset_plan(bt_reset, B, T)
    cu_list = plan["cu_list"]
    num_segs = plan["num_segs"]
    first_seg = plan["first_seg"]
    last_seg = plan["last_seg"]
    reset_flat_indices = plan["reset_flat_indices"]

    q_flat = q.reshape(1, B * T, HK, K).contiguous()
    k_flat = k.reshape(1, B * T, HK, K).contiguous()
    v_flat = v.reshape(1, B * T, HV, V).contiguous()
    g_flat = g.reshape(1, B * T, HV, K)
    if reset_flat_indices:
        g_flat = torch.where(bt_reset.reshape(1, B * T, 1, 1), 0.0, g_flat)
    elif not g_flat.is_contiguous():
        g_flat = g_flat.contiguous()
    beta_flat = beta.reshape(1, B * T, HV).contiguous()

    init_orig = options["initial_state"]
    if init_orig is not None:
        init_seg = torch.zeros((num_segs, *init_orig.shape[1:]), dtype=init_orig.dtype, device=init_orig.device)
        for b, s_id in enumerate(first_seg):
            if s_id is not None:
                init_seg[s_id].copy_(init_orig[b])
    else:
        init_seg = None

    def _alloc_flat_aux(t):
        if t is None:
            return None
        return torch.empty((1, t.shape[1], B * T, *t.shape[3:]), dtype=t.dtype, device=t.device)

    sub_opts = dict(options)
    sub_opts.update(
        q=q_flat, k=k_flat, v=v_flat, g=g_flat, beta=beta_flat,
        initial_state=init_seg, cu_seqlens=cu_list, chunk_indices=None,
        q_hat_out=_alloc_flat_aux(options["q_hat_out"]),
        k_hat_out=_alloc_flat_aux(options["k_hat_out"]),
        q_rstd_out=_alloc_flat_aux(options["q_rstd_out"]),
        k_rstd_out=_alloc_flat_aux(options["k_rstd_out"]),
        beta_eff_out=_alloc_flat_aux(options["beta_eff_out"]),
    )
    res = list(npu_chunk_kda_fwd(**sub_opts))

    def _unflatten_head_major(t):
        if t is None:
            return None
        h_dim = t.shape[1]
        tail = t.shape[3:]
        return t.reshape(1, h_dim, B, T, *tail).squeeze(0).permute(1, 0, 2, *range(3, 3 + len(tail))).contiguous()

    res[0] = res[0].reshape(B, T, HV, V).contiguous()
    if res[1] is not None:
        last_idx = torch.tensor(last_seg, dtype=torch.long, device=res[1].device)
        res[1] = res[1].index_select(0, last_idx).contiguous()
    for idx_i in range(2, 10):
        res[idx_i] = _unflatten_head_major(res[idx_i])
    for name in ("q_hat_out", "k_hat_out", "q_rstd_out", "k_rstd_out", "beta_eff_out"):
        if options[name] is not None and sub_opts[name] is not None:
            options[name].copy_(_unflatten_head_major(sub_opts[name]))
    # Stamp -inf onto reset token positions in gk so backward reconstructs
    # the exact split plan directly from gk (no global dict / no address reuse).
    if res[2] is not None and reset_flat_indices:
        res[2] = torch.where(bt_reset.unsqueeze(1).unsqueeze(-1), float("-inf"), res[2])
    res[-1] = init_orig
    return tuple(res)


_KDA_RESET_CHECKED = [False]


def npu_chunk_kda_fwd(q, k, v, g, beta, scale=None, chunk_size=64, *,
                      layout="BSND", initial_state=None,
                      output_final_state=False, cu_seqlens=None,
                      chunk_indices=None, safe_gate=False, lower_bound=None,
                      use_gate_in_kernel=False, A_log=None, dt_bias=None,
                      disable_recompute=False,
                      return_intermediate_states=False, state_v_first=False,
                      epsilon=1e-6, use_qk_l2norm_in_kernel=False,
                      use_beta_sigmoid_in_kernel=False,
                      allow_neg_eigval=False, use_exp2=True,
                      # 反向 L2 norm 保存值出口：传入自己的张量才导出，
                      # 不传（None）就是空槽，接口不报错、老行为不变。
                      q_hat_out=None, k_hat_out=None, q_rstd_out=None,
                      k_rstd_out=None, beta_eff_out=None, cu_seqlens_cpu=None):
    """Run KDA forward. Resolve scale on the logical K before any padding.

    If supplied, cu_seqlens_cpu must mirror cu_seqlens. Device values are
    not copied back to compare against this caller-owned CPU metadata.
    """
    import torch
    from ._kda_policy import _is_kda_bwd_arch22

    raw_cu_seqlens = cu_seqlens
    raw_chunk_indices = chunk_indices
    scale, epsilon, use_exp2, lower_bound = _kda_forward_defaults(
        q, scale, epsilon, use_exp2, lower_bound)
    if chunk_size in (32, 64) and isinstance(q, torch.Tensor) and 0 in q.shape and _is_kda_bwd_arch22(q):
        _validate_kda_empty_metadata(
            cu_seqlens, chunk_indices, device=q.device,
            tensors=(("k", k), ("v", v), ("g", g), ("beta", beta),
                     ("A_log", A_log), ("dt_bias", dt_bias), ("initial_state", initial_state),
                     ("q_hat_out", q_hat_out), ("k_hat_out", k_hat_out),
                     ("q_rstd_out", q_rstd_out), ("k_rstd_out", k_rstd_out),
                     ("beta_eff_out", beta_eff_out)))
    raw_inputs = (
        ("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta),
        ("A_log", A_log), ("dt_bias", dt_bias), ("initial_state", initial_state),
        ("cu_seqlens", raw_cu_seqlens), ("chunk_indices", raw_chunk_indices),
    )
    raw_aux = (
        ("q_hat_out", q_hat_out), ("k_hat_out", k_hat_out),
        ("q_rstd_out", q_rstd_out), ("k_rstd_out", k_rstd_out),
        ("beta_eff_out", beta_eff_out),
    )
    _validate_kda_aux_overlap(raw_inputs, raw_aux)
    if isinstance(A_log, torch.Tensor) and A_log.dtype != torch.float32:
        A_log = A_log.float()
    if isinstance(dt_bias, torch.Tensor) and dt_bias.dtype != torch.float32:
        dt_bias = dt_bias.float()
    cu_seqlens = _kda_forward_cpu_offsets(q, cu_seqlens, cu_seqlens_cpu, layout, initial_state)
    options = dict(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale, chunk_size=chunk_size, layout=layout,
        initial_state=initial_state, output_final_state=output_final_state, cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices, safe_gate=safe_gate, lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel, A_log=A_log, dt_bias=dt_bias,
        disable_recompute=disable_recompute, return_intermediate_states=return_intermediate_states,
        state_v_first=state_v_first, epsilon=epsilon, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel, allow_neg_eigval=allow_neg_eigval,
        use_exp2=use_exp2, q_hat_out=q_hat_out, k_hat_out=k_hat_out,
        q_rstd_out=q_rstd_out, k_rstd_out=k_rstd_out, beta_eff_out=beta_eff_out)
    # Step 2: Reserved trailing capacity (cu_seqlens[-1] < T_buf) on Arch22.
    if (cu_seqlens is not None and isinstance(q, torch.Tensor)
            and layout in ("BSND", "BNSD", "TND", "NTD") and _is_kda_bwd_arch22(q)):
        rank3 = q.ndim == 3
        t_axis = (0 if layout == "TND" else 1) if rank3 else (1 if layout == "BSND" else 2)
        head_t_axis = 1 if rank3 else 2
        t_buf = int(q.shape[t_axis])
        valid_t = _kda_extract_cu_last(cu_seqlens)
        if valid_t is not None and 0 <= valid_t < t_buf:
            if valid_t == 0:
                head_axis = (1 if layout == "TND" else 0) if rank3 else (2 if layout == "BSND" else 1)
                hv = int(v.shape[head_axis])
                kd, vd = int(k.shape[-1]), int(v.shape[-1])
                num_seqs = (int(cu_seqlens.numel()) if hasattr(cu_seqlens, "numel") else len(cu_seqlens)) - 1
                rows, cols = (vd, kd) if state_v_first else (kd, vd)
                o_zero = torch.zeros_like(v)
                if output_final_state:
                    ht_out = (
                        initial_state.clone() if initial_state is not None
                        else torch.zeros((num_seqs, hv, rows, cols), dtype=torch.float32, device=q.device)
                    )
                else:
                    ht_out = None
                hm_k = (hv, t_buf, kd) if rank3 else (1, hv, t_buf, kd)
                hm_v = (hv, t_buf, vd) if rank3 else (1, hv, t_buf, vd)
                hm_m = (hv, t_buf, int(chunk_size)) if rank3 else (1, hv, t_buf, int(chunk_size))
                gk_out = torch.zeros(hm_k, dtype=torch.float32, device=q.device) if (not use_gate_in_kernel or disable_recompute) else None
                aqk_out = torch.zeros(hm_m, dtype=torch.float32, device=q.device)
                akk_out = torch.zeros(hm_m, dtype=torch.float32, device=q.device)
                w_out = torch.zeros(hm_k, dtype=torch.float32, device=q.device) if disable_recompute else None
                u_out = torch.zeros(hm_v, dtype=torch.float32, device=q.device) if disable_recompute else None
                qg_out = torch.zeros(hm_k, dtype=torch.float32, device=q.device) if disable_recompute else None
                kg_out = torch.zeros(hm_k, dtype=torch.float32, device=q.device) if disable_recompute else None
                vn_out = torch.zeros(hm_v, dtype=torch.float32, device=q.device) if disable_recompute else None
                h_sh = (0, hv, rows, cols) if rank3 else (1, 0, hv, rows, cols)
                h_dtype = q.dtype if (return_intermediate_states and not disable_recompute) else torch.float32
                h_out = torch.empty(h_sh, dtype=h_dtype, device=q.device) if (disable_recompute or return_intermediate_states) else None
                for name in ("q_hat_out", "k_hat_out", "q_rstd_out", "k_rstd_out", "beta_eff_out"):
                    if options[name] is not None:
                        options[name].zero_()
                return (o_zero, ht_out, gk_out, aqk_out, akk_out, w_out, u_out, qg_out, kg_out, vn_out, h_out, initial_state)
            sub_opts = dict(options)
            sub_opts.update(
                q=_kda_slice_axis(q, t_axis, valid_t),
                k=_kda_slice_axis(k, t_axis, valid_t),
                v=_kda_slice_axis(v, t_axis, valid_t),
                g=_kda_slice_axis(g, t_axis, valid_t),
                beta=_kda_slice_axis(beta, t_axis, valid_t),
            )
            aux_names = ("q_hat_out", "k_hat_out", "q_rstd_out", "k_rstd_out", "beta_eff_out")
            for name in aux_names:
                orig_aux = options[name]
                if orig_aux is not None:
                    sh = list(orig_aux.shape)
                    sh[head_t_axis] = valid_t
                    sub_opts[name] = torch.empty(sh, dtype=orig_aux.dtype, device=orig_aux.device)
            prev_rc = _KDA_RESET_CHECKED[0]
            _KDA_RESET_CHECKED[0] = True
            try:
                res = list(npu_chunk_kda_fwd(**sub_opts))
            finally:
                _KDA_RESET_CHECKED[0] = prev_rc
            res[0] = _kda_zero_pad_axis(res[0], t_axis, t_buf)
            for idx_i in range(2, 10):
                res[idx_i] = _kda_zero_pad_axis(res[idx_i], head_t_axis, t_buf)
            for name in aux_names:
                orig_aux = options[name]
                if orig_aux is not None and sub_opts[name] is not None:
                    orig_aux.zero_()
                    slices = [slice(None)] * orig_aux.ndim
                    slices[head_t_axis] = slice(0, valid_t)
                    orig_aux[tuple(slices)].copy_(sub_opts[name])
            res[-1] = initial_state
            return tuple(res)
    # Step 3: FP32 dense gate = -inf hard reset via synthetic varlen split.
    if (not _KDA_RESET_CHECKED[0] and not use_gate_in_kernel and cu_seqlens is None and layout == "BSND"
            and isinstance(q, torch.Tensor) and isinstance(g, torch.Tensor)
            and q.ndim == 4 and g.dtype == torch.float32
            and _is_kda_bwd_arch22(q) and bool(torch.isneginf(g).any().item())):
        split_res = _kda_fwd_gate_reset_split(options)
        if split_res is not None:
            return split_res
    # Step 4: Fast BF16 C64 (128, 128) reuse for small KV / GQA / A_log=None / state_v_first,
    # plus general zero-padding for non-native (K, V) <= 128 on Arch22.
    if (getattr(k, "ndim", 0) in (3, 4) and getattr(v, "ndim", 0) == getattr(k, "ndim", 0)
            and chunk_size in (32, 64) and isinstance(q, torch.Tensor)
            and 0 not in q.shape and _is_kda_bwd_arch22(q)):
        kd, vd = int(k.shape[-1]), int(v.shape[-1])
        rank3 = q.ndim == 3
        head_axis = (1 if layout == "TND" else 0) if rank3 else (2 if layout == "BSND" else 1)
        head_hm_axis = 0 if rank3 else 1
        hk = int(q.shape[head_axis])
        hv = int(v.shape[head_axis])
        fast128_ok = (
            1 <= kd <= 128 and 1 <= vd <= 128
            and int(chunk_size) == 64
            and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
            and beta.dtype in (torch.bfloat16, torch.float32)
            and g.dtype in (torch.bfloat16, torch.float32)
            and bool(use_gate_in_kernel) and bool(safe_gate)
            and -5.0 <= float(lower_bound) < 0.0
            and bool(use_exp2) and float(epsilon) == 1e-6
            and not bool(use_beta_sigmoid_in_kernel) and not bool(allow_neg_eigval)
            and hk > 0 and hv >= hk and hv % hk == 0
        )
        need_fast128 = fast128_ok and (
            kd != 128 or vd != 128 or hk != hv or A_log is None or bool(state_v_first)
        )
        need_general_pad = (
            not need_fast128
            and (kd, vd) not in _KDA_ARCH22_NATIVE_KV
            and 1 <= kd <= 128 and 1 <= vd <= 128
        )
        if need_fast128 or need_general_pad:
            from torch.nn.functional import pad
            target = 128 if need_fast128 else (64 if max(kd, vd) <= 64 else (100 if max(kd, vd) <= 100 else 128))
            g_rep = (hv // hk) if need_fast128 else 1
            absorb_svf = need_fast128 and bool(state_v_first)
            rows, cols = (kd, vd) if absorb_svf else ((vd, kd) if state_v_first else (kd, vd))
            sub_opts = dict(options)
            if g_rep > 1 and kd != target:
                def _fwd_rep_pad(x):
                    sh = list(x.shape)
                    sh[head_axis:head_axis + 1] = [hk, g_rep]
                    sh[-1] = target
                    out = x.new_zeros(sh)
                    out[..., :kd].copy_(x.unsqueeze(head_axis + 1))
                    sh_flat = list(x.shape)
                    sh_flat[head_axis] = hv
                    sh_flat[-1] = target
                    return out.view(sh_flat)

                q_in = _fwd_rep_pad(q)
                k_in = _fwd_rep_pad(k)
            else:
                q_in = q.repeat_interleave(g_rep, dim=head_axis) if g_rep > 1 else q
                k_in = k.repeat_interleave(g_rep, dim=head_axis) if g_rep > 1 else k
                if kd != target:
                    q_in = pad(q_in, (0, target - kd))
                    k_in = pad(k_in, (0, target - kd))
            v_in = pad(v, (0, target - vd)) if vd != target else v
            g_in = pad(g, (0, target - kd)) if kd != target else g
            a_log_in = (
                torch.zeros(hv, dtype=torch.float32, device=q.device)
                if (need_fast128 and A_log is None) else A_log
            )
            dt_bias_in = _kda_pad_dt_bias(dt_bias, hv, kd, target)
            init_in = initial_state
            if absorb_svf and init_in is not None:
                init_in = init_in.transpose(-1, -2).contiguous()
            init_in = (
                pad(init_in, (0, target - cols, 0, target - rows)).contiguous()
                if init_in is not None and (rows != target or cols != target) else init_in
            )

            def _alloc_hat(orig_t):
                if orig_t is None:
                    return None
                ht_dtype = torch.bfloat16 if need_fast128 else orig_t.dtype
                if kd == target and g_rep == 1 and orig_t.dtype == ht_dtype:
                    return orig_t
                sh = list(orig_t.shape)
                if g_rep > 1:
                    sh[head_hm_axis] = hv
                sh[-1] = target
                return torch.empty(sh, dtype=ht_dtype, device=orig_t.device)

            def _alloc_rstd(orig_t):
                if orig_t is None or g_rep == 1:
                    return orig_t
                sh = list(orig_t.shape)
                sh[head_hm_axis] = hv
                return torch.empty(sh, dtype=orig_t.dtype, device=orig_t.device)

            sub_opts.update(
                q=q_in, k=k_in, v=v_in, g=g_in,
                A_log=a_log_in, dt_bias=dt_bias_in, initial_state=init_in,
                state_v_first=False if absorb_svf else state_v_first,
                q_hat_out=_alloc_hat(q_hat_out),
                k_hat_out=_alloc_hat(k_hat_out),
                q_rstd_out=_alloc_rstd(q_rstd_out),
                k_rstd_out=_alloc_rstd(k_rstd_out),
            )
            prev_rc = _KDA_RESET_CHECKED[0]
            _KDA_RESET_CHECKED[0] = True
            try:
                res = list(npu_chunk_kda_fwd(**sub_opts))
            finally:
                _KDA_RESET_CHECKED[0] = prev_rc
            if vd != target:
                res[0] = None if res[0] is None else res[0][..., :vd].contiguous()
                for idx_i in (6, 9):
                    res[idx_i] = None if res[idx_i] is None else res[idx_i][..., :vd].contiguous()
            if kd != target:
                for idx_i in (2, 5, 7, 8):
                    res[idx_i] = None if res[idx_i] is None else res[idx_i][..., :kd].contiguous()
            if rows != target or cols != target:
                res[1] = None if res[1] is None else res[1][..., :rows, :cols].contiguous()
                res[10] = None if res[10] is None else res[10][..., :rows, :cols].contiguous()
            if absorb_svf:
                if res[1] is not None:
                    res[1] = res[1].transpose(-1, -2).contiguous()
                if res[10] is not None:
                    res[10] = res[10].transpose(-1, -2).contiguous()

            def _copy_back_hm(dst, src, crop_last=None):
                if dst is None or src is dst:
                    return
                view = src
                if g_rep > 1:
                    sl = [slice(None)] * view.ndim
                    sl[head_hm_axis] = slice(0, hv, g_rep)
                    view = view[tuple(sl)]
                if crop_last is not None:
                    view = view[..., :crop_last]
                dst.copy_(view)

            _copy_back_hm(q_hat_out, sub_opts["q_hat_out"], kd)
            _copy_back_hm(k_hat_out, sub_opts["k_hat_out"], kd)
            _copy_back_hm(q_rstd_out, sub_opts["q_rstd_out"], None)
            _copy_back_hm(k_rstd_out, sub_opts["k_rstd_out"], None)
            res[-1] = initial_state
            return tuple(res)
    raw_inputs = (
        ("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta),
        ("A_log", A_log), ("dt_bias", dt_bias), ("initial_state", initial_state),
        ("cu_seqlens", raw_cu_seqlens), ("chunk_indices", raw_chunk_indices),
    )
    raw_aux = (
        ("q_hat_out", q_hat_out), ("k_hat_out", k_hat_out),
        ("q_rstd_out", q_rstd_out), ("k_rstd_out", k_rstd_out),
        ("beta_eff_out", beta_eff_out),
    )
    if getattr(k, "ndim", 0) in (3, 4) and getattr(v, "ndim", 0) in (3, 4):
        pair = k.shape[-1], v.shape[-1]
        if pair == (256, 256) and chunk_size in (32, 64) and isinstance(q, torch.Tensor) and _is_kda_bwd_arch22(q):
            _validate_kda_finite_scalars(scale, lower_bound)
            _validate_kda_aux_overlap(raw_inputs, raw_aux)
            return _npu_chunk_kda_fwd_arch22(**options)
        if chunk_size in (32, 64) and (pair in _KDA_FWD_PAD_DIM or pair in ((64, 64), (128, 128))):
            if not all(isinstance(x, torch.Tensor) for x in (q, k, v, g, beta)):
                raise RuntimeError("npu_chunk_kda_fwd: expected tensor q/k/v/g/beta")
            head_axis = (
                (1 if layout == "TND" else 0) if q.ndim == 3
                else (2 if layout == "BSND" else 1)
            )
            valid_layout_rank = (
                layout in ("BSND", "BNSD", "TND", "NTD")
                and q.ndim == (3 if layout in ("TND", "NTD") else 4)
                and v.ndim == q.ndim
            )
            valid_gva = (
                valid_layout_rank
                and q.shape[head_axis] > 0
                and v.shape[head_axis] >= q.shape[head_axis]
                and v.shape[head_axis] % q.shape[head_axis] == 0
            )
            is_gva = valid_gva and q.shape[head_axis] != v.shape[head_axis]
            small_bf16 = (
                q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16
                and v.dtype == torch.bfloat16
                and pair in ((60, 60), (64, 32), (64, 64), (100, 100))
                and valid_gva
            )
            # Match the fused beta sigmoid's FP32 caches when beta is supplied
            # precomputed. Keep the KV64 safe gate path on its existing route.
            small_fp16_v2 = (
                q.dtype == torch.float16 and k.dtype == torch.float16
                and v.dtype == torch.float16
                and (pair == (100, 100) or (pair == (64, 64) and not use_gate_in_kernel))
                and valid_gva
            )
            general_gate = use_gate_in_kernel and (not safe_gate or A_log is None)
            extended = (chunk_size == 32 or q.dtype == torch.float32 or small_bf16 or small_fp16_v2 or is_gva
                        or general_gate or (0 in q.shape) or use_qk_l2norm_in_kernel
                        or use_beta_sigmoid_in_kernel or allow_neg_eigval or not use_exp2
                        or epsilon != 1e-6 or any(t is not None for t in
                            (q_hat_out, k_hat_out, q_rstd_out, k_rstd_out, beta_eff_out)))
            if extended and _is_kda_bwd_arch22(q):
                _validate_kda_finite_scalars(scale, lower_bound)
                _validate_kda_aux_overlap(raw_inputs, raw_aux)
                if pair in ((60, 60), (100, 100)) and use_qk_l2norm_in_kernel and not use_exp2:
                    return _kda_c64_pad_reuse_forward(_npu_chunk_kda_fwd_arch22, **options)
                return _npu_chunk_kda_fwd_arch22(**options)
            if pair in _KDA_FWD_PAD_DIM:
                return _chunk_kda_fwd_padded(**options)
    return _npu_chunk_kda_fwd_base(**options)


def _chunk_kda_fwd_padded(q, k, v, g, beta, *, initial_state, dt_bias, state_v_first, **options):
    """Run one existing C64 forward with zero-extended feature dimensions."""
    import torch
    from torch.nn.functional import pad

    from ._kda_policy import _is_kda_bwd_arch22

    if not all(isinstance(x, torch.Tensor) for x in (q, k, v, g, beta)):
        raise RuntimeError("npu_chunk_kda_fwd: small KV requires tensor q/k/v/g/beta")
    if not _is_kda_bwd_arch22(q):
        raise RuntimeError("npu_chunk_kda_fwd: small KV requires A2/A3")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise RuntimeError("npu_chunk_kda_fwd: small KV requires matching FP16 or BF16 q/k/v")
    layout = _char_code("npu_chunk_kda_fwd", "layout", options["layout"])
    expected_rank = 3 if layout in (_LAYOUT_CODES["TND"], _LAYOUT_CODES["NTD"]) else 4
    if q.ndim != expected_rank or v.ndim != expected_rank:
        raise RuntimeError("npu_chunk_kda_fwd: input rank does not match layout")
    kd, vd = k.shape[-1], v.shape[-1]
    dim = _KDA_FWD_PAD_DIM[kd, vd]
    # Check logical widths before padding so an invalid input cannot be
    # mistaken for a valid physical tensor by the native shape checks.
    if q.shape != k.shape or g.shape != (*v.shape[:-1], kd) or beta.shape != v.shape[:-1]:
        raise RuntimeError(
            "npu_chunk_kda_fwd: expected matching q/k shapes, g shaped like v with K channels, "
            "and beta shaped like v without V")
    rows, cols = (vd, kd) if state_v_first else (kd, vd)
    if initial_state is not None and (
            not isinstance(initial_state, torch.Tensor)
            or initial_state.ndim != 4
            or initial_state.shape[-2:] != (rows, cols)):
        raise RuntimeError("npu_chunk_kda_fwd: invalid initial_state dimensions for small KV")
    if any(options[name] is not None for name in
           ("q_hat_out", "k_hat_out", "q_rstd_out", "k_rstd_out", "beta_eff_out")):
        raise RuntimeError("npu_chunk_kda_fwd: small KV does not export auxiliary outputs")
    if (options["use_qk_l2norm_in_kernel"] or options["use_beta_sigmoid_in_kernel"]
            or options["allow_neg_eigval"]
            or (options["use_exp2"] is not None and not options["use_exp2"])):
        raise RuntimeError(
            "npu_chunk_kda_fwd: small KV requires default norm, beta, eigval and exp2 switches")

    pad_dt_bias = kd != dim and options["use_gate_in_kernel"] and dt_bias is not None
    if pad_dt_bias:
        heads = v.shape[-2] if layout in (_LAYOUT_CODES["BSND"], _LAYOUT_CODES["TND"]) else v.shape[-3]
        if not isinstance(dt_bias, torch.Tensor) or dt_bias.shape != (heads * kd,):
            raise RuntimeError("npu_chunk_kda_fwd: dt_bias must have shape [HV*K]")

    if kd != dim:
        q, k, g = (pad(x, (0, dim - kd)) for x in (q, k, g))
        if pad_dt_bias:
            dt_bias = pad(dt_bias.reshape(heads, kd), (0, dim - kd)).flatten()
    v = pad(v, (0, dim - vd))
    state = None if initial_state is None else pad(initial_state, (0, dim - cols, 0, dim - rows))
    # Keep the caller's scale (defined by logical K) and temporal Aqk/Akk.
    o, ht, gk, aqk, akk, w, u, qg, kg, v_new, h, _ = _npu_chunk_kda_fwd_base(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=state, dt_bias=dt_bias,
        state_v_first=state_v_first, **options)

    def crop(x, width):
        if x is None or width == dim:
            return x
        return x[..., :width].contiguous()

    def crop_state(x):
        return None if x is None else x[..., :rows, :cols].contiguous()

    return (crop(o, vd), crop_state(ht), crop(gk, kd), aqk, akk, crop(w, kd),
            crop(u, vd), crop(qg, kd), crop(kg, kd), crop(v_new, vd),
            crop_state(h), initial_state)


def _npu_chunk_kda_fwd_arch22(q, k, v, g, beta, scale, chunk_size=64, *,
                      layout="BSND", initial_state=None,
                      output_final_state=False, cu_seqlens=None,
                      chunk_indices=None, safe_gate=False, lower_bound=None,
                      use_gate_in_kernel=False, A_log=None, dt_bias=None,
                      disable_recompute=False,
                      return_intermediate_states=False, state_v_first=False,
                      epsilon=1e-6, use_qk_l2norm_in_kernel=False,
                      use_beta_sigmoid_in_kernel=False,
                      allow_neg_eigval=False, use_exp2=True,
                      # 反向 L2 norm 保存值出口：传入自己的张量才导出，
                      # 不传（None）就是空槽，接口不报错、老行为不变。
                      q_hat_out=None, k_hat_out=None, q_rstd_out=None,
                      k_rstd_out=None, beta_eff_out=None):
    import torch

    # SL2 computes gate and beta in FP32. These promotions preserve every
    # input value; Q/K/V retain their caller-owned dtype and storage.
    if g.dtype in (torch.float16, torch.bfloat16):
        g = g.float()
    if beta.dtype in (torch.float16, torch.bfloat16):
        beta = beta.float()
    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    result = _op("npu_chunk_kda_fwd")(
        q, k, v, g, beta, A_log, dt_bias, initial_state,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_chunk_kda_fwd", "layout", layout),
        float(scale), chunk_size, bool(safe_gate),
        -5.0 if lower_bound is None else float(lower_bound),
        bool(use_gate_in_kernel), bool(state_v_first),
        1e-6 if epsilon is None else float(epsilon),
        bool(use_qk_l2norm_in_kernel), bool(use_beta_sigmoid_in_kernel),
        bool(allow_neg_eigval), True if use_exp2 is None else bool(use_exp2),
        bool(output_final_state), bool(disable_recompute),
        bool(return_intermediate_states),
        q_hat_out, k_hat_out, q_rstd_out, k_rstd_out, beta_eff_out,
        _current_stream_ptr(),
    )
    res = (*result, initial_state)
    if return_intermediate_states and not disable_recompute and res[10] is not None and res[10].dtype != q.dtype:
        res = (*res[:10], res[10].to(q.dtype), *res[11:])
    return res


def _npu_chunk_kda_fwd_base(q, k, v, g, beta, scale, chunk_size=64, *,
                      layout="BSND", initial_state=None,
                      output_final_state=False, cu_seqlens=None,
                      chunk_indices=None, safe_gate=False, lower_bound=None,
                      use_gate_in_kernel=False, A_log=None, dt_bias=None,
                      disable_recompute=False,
                      return_intermediate_states=False, state_v_first=False,
                      epsilon=1e-6, use_qk_l2norm_in_kernel=False,
                      use_beta_sigmoid_in_kernel=False,
                      allow_neg_eigval=False, use_exp2=True,
                      # 反向 L2 norm 保存值出口：传入自己的张量才导出，
                      # 不传（None）就是空槽，接口不报错、老行为不变。
                      q_hat_out=None, k_hat_out=None, q_rstd_out=None,
                      k_rstd_out=None, beta_eff_out=None):
    """KDA chunked forward, returning the saved tensors the backward needs.

    ``disable_recompute`` is what makes `w`/`u`/`qg`/`kg`/`v_new` real outputs
    rather than null handles, and `chunk_indices` defaults to the canonical
    sequence-major list the kernel expects.  The trailing value is the caller's
    own ``initial_state``, which the operator updates in place (the reference
    API returns it the same way).

    ``epsilon`` / ``use_qk_l2norm_in_kernel`` / ``use_beta_sigmoid_in_kernel``
    / ``allow_neg_eigval`` / ``use_exp2`` 是组合入口的归一化与 gate 语义开关。
    chunk64 沿用三算子组合场景；chunk32 走公开 V2 的融合分支，只接受
    bfloat16 q/k/v、K=V=128、safe_gate=True、核内 norm/sigmoid、
    allow_neg_eigval=False 和 use_exp2=True。
    """

    epsilon = 1e-6 if epsilon is None else float(epsilon)
    if not epsilon > 0.0:
        raise RuntimeError(
            "npu_chunk_kda_fwd: epsilon must be a positive finite number.")
    import torch

    # This entry receives physical dimensions after the small-KV adapter.
    key_dim = int(k.shape[-1])
    value_dim = int(v.shape[-1])
    if key_dim != value_dim or key_dim not in _KDA_FWD_SUPPORTED_KV_DIMS:
        if (key_dim, value_dim) in _KDA_FWD_PAD_DIM:
            raise RuntimeError(
                "npu_chunk_kda_fwd: small KV requires chunk_size=64 on A2/A3, "
                f"but got chunk_size={chunk_size} for K={key_dim}, V={value_dim}.")
        raise RuntimeError(
            "npu_chunk_kda_fwd: K/V must both be 64 or both be 128 "
            "(mixed K/V and other dims are not supported), "
            f"but got K={key_dim}, V={value_dim}.")
    use_qk_l2norm_in_kernel = bool(use_qk_l2norm_in_kernel)
    use_beta_sigmoid_in_kernel = bool(use_beta_sigmoid_in_kernel)
    allow_neg_eigval = bool(allow_neg_eigval)
    use_exp2 = True if use_exp2 is None else bool(use_exp2)
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise RuntimeError(
            "npu_chunk_kda_fwd: allow_neg_eigval=True requires "
            "use_beta_sigmoid_in_kernel=True.")
    if int(chunk_size) == 32:
        # chunk32 单 kernel 只在 Ascend950 编译;Python 层提前给出可读报错,
        # 避免 A2/A3 上路由到无实现的 TilingKey 32。
        npu_ns = getattr(torch, "npu", None)
        get_device_name = getattr(npu_ns, "get_device_name", None) if npu_ns is not None else None
        device_name = str(get_device_name(q.device)) if get_device_name is not None else ""
        if "Ascend950" not in device_name:
            raise RuntimeError(
                "npu_chunk_kda_fwd: chunk_size=32 (fused kernel) requires Ascend950, "
                f"but got device '{device_name or 'unknown'}'.")
        if not bool(safe_gate):
            raise RuntimeError(
                "npu_chunk_kda_fwd: chunk_size=32 currently requires safe_gate=True.")
        if float(epsilon) != 1e-6:
            raise RuntimeError(
                "npu_chunk_kda_fwd: chunk_size=32 fixes epsilon at 1e-6; "
                "other values are not plumbed to the fused kernel and would be "
                "silently dropped.")
        if not (q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16
                and v.dtype == torch.bfloat16 and key_dim == 128 and value_dim == 128
                and use_qk_l2norm_in_kernel and use_beta_sigmoid_in_kernel
                and not allow_neg_eigval and use_exp2):
            raise RuntimeError(
                "npu_chunk_kda_fwd: chunk_size=32 requires bfloat16 q/k/v, K=V=128, "
                "use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, "
                "allow_neg_eigval=False and use_exp2=True.")
        if not bool(use_gate_in_kernel) or A_log is None:
            raise RuntimeError(
                "npu_chunk_kda_fwd: chunk_size=32 (fused kernel) requires "
                "use_gate_in_kernel=True with A_log.")
        if disable_recompute or return_intermediate_states:
            raise RuntimeError(
                "npu_chunk_kda_fwd: chunk_size=32 (fused kernel) does not export "
                "intermediate states (disable_recompute/return_intermediate_states "
                "must be False).")
        if any(value is not None for value in
               (q_hat_out, k_hat_out, q_rstd_out, k_rstd_out, beta_eff_out)):
            raise RuntimeError(
                "npu_chunk_kda_fwd: chunk_size=32 (fused kernel) does not export "
                "backward saved values (q_hat/k_hat/q_rstd/k_rstd/beta_eff).")
    elif (use_qk_l2norm_in_kernel or use_beta_sigmoid_in_kernel
            or allow_neg_eigval or not use_exp2):
        _bf16_k128_v2 = (q.dtype == torch.bfloat16 and key_dim == 128
                         and value_dim == 128 and int(chunk_size) == 64)
        _c64_preproc = (q.dtype in (torch.float16, torch.bfloat16)
                        and ((key_dim == 64 and value_dim == 64)
                             or (key_dim == 128 and value_dim == 128))
                        and int(chunk_size) == 64 and bool(use_exp2))
        if not (_bf16_k128_v2 or _c64_preproc):
            raise RuntimeError(
                "npu_chunk_kda_fwd: non-default gate/L2norm switches require "
                "chunk_size=64 with K=V in {64, 128} (FP16/BF16, use_exp2=True) "
                "or the BF16 K=V=128 three-stage scenario.")

    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    # dense batch:chunk32 融合 kernel 原生支持——
    # 单次启动内按任务(task = batch*HV + value_head)循环,替代逐 batch 递归+cat。
    # (历史:python 逐 b 拆分曾用于规避 kernel 只认 B=1 与图内多 launch 的
    # 1~3 ULP 地址敏感,见 runs/20261021-issue174;单启动任务化后两者均不复存在。)

    if int(chunk_size) == 32:
        canonical_indices = _canonical_chunk_indices(cu_seqlens, chunk_size) \
            if cu_seqlens is not None else None
        if chunk_indices is None:
            chunk_indices = canonical_indices
        else:
            chunk_indices = [int(value) for value in chunk_indices]
            if canonical_indices is None or chunk_indices != canonical_indices:
                raise RuntimeError(
                    "npu_chunk_kda_fwd: chunk_indices must use canonical "
                    "sequence-major order and requires cu_seqlens.")
    elif cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    # Arch22 C64 accepts BF16/FP32 gates. Promote only the FP16 inputs.
    if int(chunk_size) == 64 and (g.dtype == torch.float16 or beta.dtype == torch.float16):
        from ._kda_policy import _is_kda_bwd_arch22

        if _is_kda_bwd_arch22(q):
            if g.dtype == torch.float16:
                g = g.float()
            if beta.dtype == torch.float16:
                beta = beta.float()

    # chunk32 的 q/k/v 目标只保留 BF16；g/beta 的 BF16/FP32 原生组合由 host 处理。
    if int(chunk_size) == 32 and bool(use_gate_in_kernel) and A_log is not None and dt_bias is None:
        # issue #829 契约:dt_bias=None ⇔ dt≡0。host 补零张量(fp32 [HV*K],HV 由
        # A_log 形状读出),kernel 内 raw = g + 0 与原语义逐位等价,免改 kernel/dispatcher。
        dt_bias = torch.zeros(int(A_log.shape[0]) * key_dim, dtype=torch.float32, device=q.device)
    # chunk32 融合 kernel 的 state IO 只有 K-first([seq,HV,K,V])一种形态;
    # state_v_first=True 在 host 侧吸收:istate 末两维转置进、final_state 转置回,
    # 与 kernel/dispatcher 零耦合(dense/varlen 同路径)。
    svf_absorb = (int(chunk_size) == 32 and bool(state_v_first)
                  and (initial_state is not None or output_final_state))
    caller_initial_state = initial_state
    if svf_absorb:
        if initial_state is not None:
            initial_state = initial_state.transpose(-1, -2).contiguous()
        state_v_first = False
    result = _op("npu_chunk_kda_fwd")(
        q, k, v, g, beta, A_log, dt_bias, initial_state,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_chunk_kda_fwd", "layout", layout),
        float(scale), chunk_size,
        bool(safe_gate),
        -5.0 if lower_bound is None else float(lower_bound),
        bool(use_gate_in_kernel), bool(state_v_first),
        epsilon, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel,
        allow_neg_eigval, use_exp2,
        bool(output_final_state), bool(disable_recompute),
        bool(return_intermediate_states),
        q_hat_out, k_hat_out, q_rstd_out, k_rstd_out, beta_eff_out,
        _current_stream_ptr(),
    )
    if svf_absorb and output_final_state and result[1] is not None:
        # 转回调用方期望的 V-first 布局;尾槽仍返回调用方自己的 initial_state。
        result = (result[0], result[1].transpose(-1, -2).contiguous(), *result[2:])
    res = (*result, caller_initial_state)
    if return_intermediate_states and not disable_recompute and res[10] is not None and res[10].dtype != q.dtype:
        res = (*res[:10], res[10].to(q.dtype), *res[11:])
    return res


def npu_chunk_kda_bwd_finalize(
    q, k, v, gk, raw_g, beta, a_log, dt_bias, akk, v_new, h, dh,
    dv_scan, d_aqk, dq_raw, *, scale, lower_bound=-5.0, chunk_size=64,
    safe_gate=True, use_gate_in_kernel=True, use_exp2=True, state_v_first=False,
    q_rstd=None, k_rstd=None, cu_seqlens=None, chunk_indices=None,
    use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, output_layout=None,
):
    """Finalize KDA gradients; output_layout controls dq/dk/dv/dBeta/dG.

    raw_g/beta accept BF16/FP32; their gradients match each input.
    a_log/dt_bias and their gradients are FP32.
    Gate computation and parameter reductions remain FP32.
    On A5, use_beta_sigmoid_in_kernel is reserved and must remain False.
    """
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError(
            "npu_chunk_kda_bwd_finalize: allow_neg_eigval=True requires "
            "use_beta_sigmoid_in_kernel=True.")
    if q.ndim not in (3, 4):
        raise ValueError("q must have rank 3 or 4")
    rank3 = q.ndim == 3
    if output_layout is None:
        output_layout = "NTD" if rank3 else "BNSD"
    valid_layouts = ("NTD", "TND") if rank3 else ("BNSD", "BSND")
    if output_layout not in valid_layouts:
        raise ValueError("output_layout does not match input rank")
    if cu_seqlens is None and chunk_indices is not None:
        raise ValueError("chunk_indices requires cu_seqlens")
    if (q_rstd is None) != (k_rstd is None):
        raise ValueError("q_rstd and k_rstd must appear together")
    return _op("npu_chunk_kda_bwd_finalize")(
        q, k, v, gk, raw_g, beta, a_log, dt_bias, akk, v_new, h, dh,
        dv_scan, d_aqk, dq_raw, q_rstd, k_rstd,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        float(scale), float(lower_bound), int(chunk_size), bool(safe_gate),
        bool(use_gate_in_kernel), bool(use_exp2), bool(state_v_first),
        bool(use_beta_sigmoid_in_kernel), bool(allow_neg_eigval),
        _char_code("npu_chunk_kda_bwd_finalize", "output_layout", output_layout),
        _current_stream_ptr(),
    )


def npu_chunk_kda_bwd_prepare(
    aqk, v_new, d_o, h, *, scale, layout, chunk_size=64,
    state_v_first=False, cu_seqlens=None, chunk_indices=None,
):
    """Partial KDA gradients with contiguous head-major outputs."""
    return _op("npu_chunk_kda_bwd_prepare")(
        aqk, v_new, d_o, h, _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_chunk_kda_bwd_prepare", "layout", layout),
        float(scale), int(chunk_size), bool(state_v_first),
        _current_stream_ptr(),
    )


def npu_chunk_kda_fwd_prepare(q, k, v, g, beta, scale, chunk_size=64, *,
                              layout="BSND", cu_seqlens=None, chunk_indices=None,
                              safe_gate=False, lower_bound=None,
                              use_gate_in_kernel=False, A_log=None, dt_bias=None,
                              epsilon=1e-6, use_qk_l2norm_in_kernel=False,
                              use_beta_sigmoid_in_kernel=False,
                              allow_neg_eigval=False, use_exp2=True,
                              backward_mode="save"):
    """三算子组合里 Prepare 段的公共入口（13 个输出槽全部可选）。

    反向需要的 L2 norm 保存值（q_hat/k_hat/q_rstd/k_rstd/beta_eff）按需在这里
    导出；不传输出槽时接口只做校验并返回 13 个 None，老路径不受影响。
    """
    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    # L2 的档位契约要求 gk/aqk/w/u/kg/qg_scaled 六个槽
    # 必选，aux 只在 recompute/save 档出现。调用方省略的前置槽在这里补齐，
    # 这样"不给/只给部分输出槽"都不会报错。
    import torch

    rank3 = layout in ("TND", "NTD")
    sequence_major = layout in ("BSND", "TND")
    if rank3 and not sequence_major:
        qk_heads, seq_len, key_dim = q.shape
        value_heads, value_dim = v.shape[0], v.shape[2]
        batch = 1
    elif rank3:
        seq_len, qk_heads, key_dim = q.shape
        value_heads, value_dim = v.shape[1], v.shape[2]
        batch = 1
    elif sequence_major:
        batch, seq_len, qk_heads, key_dim = q.shape
        value_heads, value_dim = v.shape[2], v.shape[3]
    else:
        batch, qk_heads, seq_len, key_dim = q.shape
        value_heads, value_dim = v.shape[1], v.shape[3]
    key_shape = ((value_heads, seq_len, key_dim) if rank3
                 else (batch, value_heads, seq_len, key_dim))
    value_shape = ((value_heads, seq_len, value_dim) if rank3
                   else (batch, value_heads, seq_len, value_dim))
    matrix_shape = ((value_heads, seq_len, chunk_size) if rank3
                    else (batch, value_heads, seq_len, chunk_size))
    qk_head_shape = ((qk_heads, seq_len, key_dim) if rank3
                     else (batch, qk_heads, seq_len, key_dim))
    qk_scalar_shape = (qk_heads, seq_len) if rank3 else (batch, qk_heads, seq_len)
    value_scalar_shape = (value_heads, seq_len) if rank3 \
        else (batch, value_heads, seq_len)

    def _alloc(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=q.device)

    # 档位 → 需要产出的槽位（与算子文档的 backward_mode 表一致）；未选中的槽
    # 直接传 None（空槽），不参与公开 GM 写回。
    shapes = {
        "gk": (key_shape, torch.float32),
        "Aqk": (matrix_shape, q.dtype),
        "Akk": (matrix_shape, q.dtype),
        "w": (key_shape, q.dtype),
        "u": (value_shape, q.dtype),
        "qg": (key_shape, q.dtype),
        "kg": (key_shape, q.dtype),
        "qg_scaled": (key_shape, q.dtype),
        "q_hat": (qk_head_shape, q.dtype),
        "k_hat": (qk_head_shape, q.dtype),
        "q_rstd": (qk_scalar_shape, torch.float32),
        "k_rstd": (qk_scalar_shape, torch.float32),
        "beta_eff": (value_scalar_shape, torch.float32),
    }
    mode_slots = {
        "none": ("gk", "Aqk", "w", "u", "kg", "qg_scaled"),
        "forward": ("gk", "Aqk", "Akk", "w", "u", "kg", "qg_scaled"),
        "recompute": ("gk", "Aqk", "Akk", "w", "u", "kg", "qg_scaled",
                      "q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff"),
        "save": tuple(shapes),
    }
    backward_mode = str(backward_mode).lower()
    if backward_mode not in mode_slots:
        raise RuntimeError(
            "npu_chunk_kda_fwd_prepare: backward_mode must be none/forward/recompute/save.")
    selected = set(mode_slots[backward_mode])
    slots = {
        name: (_alloc(shape, dtype) if name in selected else None)
        for name, (shape, dtype) in shapes.items()
    }
    gk_out = slots["gk"]
    aqk_out = slots["Aqk"]
    akk_out = slots["Akk"]
    w_out = slots["w"]
    u_out = slots["u"]
    qg_out = slots["qg"]
    kg_out = slots["kg"]
    qg_scaled_out = slots["qg_scaled"]
    q_hat_out = slots["q_hat"]
    k_hat_out = slots["k_hat"]
    q_rstd_out = slots["q_rstd"]
    k_rstd_out = slots["k_rstd"]
    beta_eff_out = slots["beta_eff"]
    return _op("npu_chunk_kda_fwd_prepare")(
        q, k, v, g, beta, A_log, dt_bias,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_chunk_kda_fwd_prepare", "layout", layout),
        float(scale), chunk_size,
        1e-6 if epsilon is None else float(epsilon),
        bool(use_qk_l2norm_in_kernel), bool(use_gate_in_kernel),
        bool(use_beta_sigmoid_in_kernel), bool(allow_neg_eigval),
        bool(safe_gate),
        -5.0 if lower_bound is None else float(lower_bound),
        True if use_exp2 is None else bool(use_exp2),
        gk_out, aqk_out, akk_out, w_out, u_out, qg_out, kg_out,
        qg_scaled_out, q_hat_out, k_hat_out, q_rstd_out, k_rstd_out,
        beta_eff_out,
        _current_stream_ptr(),
    )


def npu_chunk_kda_fwd_finalize(qg_scaled, aqk, v_new, h, *,
                               output_layout="BSND", state_v_first=False,
                               cu_seqlens=None, chunk_indices=None):
    """KDA chunked forward 的 finalize 段（唯一的公开输出是 ``attn_out``）。

    ``output_layout`` 只描述输出的拼写：BSND/TND 是 sequence-major，
    BNSD/NTD 是 head-major；四个输入始终是 head-major（packed 拼写没有 batch
    轴）。``cu_seqlens`` 传了就按 canonical 顺序生成 ``chunk_indices``。
    """

    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, 64)
    return _op("npu_chunk_kda_fwd_finalize")(
        qg_scaled, aqk, v_new, h,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_chunk_kda_fwd_finalize", "output_layout",
                   output_layout),
        bool(state_v_first),
        _current_stream_ptr(),
    )


def npu_chunk_gated_delta_rule_fwd(q, k, v, g, beta, *, initial_state=None,
                                   output_final_state=False, chunk_size=64,
                                   cu_seqlens=None, chunk_indices=None,
                                   scale=None, use_exp2=False,
                                   use_qk_l2norm_in_kernel=False,
                                   use_gate_in_kernel=False,
                                   use_beta_sigmoid_in_kernel=False,
                                   allow_neg_eigval=False,
                                   disable_recompute=True,
                                   return_intermediate_states=False,
                                   state_v_first=False, a_log=None,
                                   dt_bias=None, layout="BNSD"):
    """Fused GDN forward: `o` plus the intermediates the backward consumes.

    ``disable_recompute`` gates g_cumsum, A and the q/k hats. ``False`` leaves
    those slots None; the kernel still normalises when asked. ``True`` exports
    g_cumsum and A. q_hat and k_hat are allocated when the kernel normalises,
    and are the caller's own q/k when chunk 64/128 leaves normalisation off.

    ``h`` follows ``return_intermediate_states``. ``beta_eff`` follows
    ``use_beta_sigmoid_in_kernel``. Neither waits on ``disable_recompute``.

    Chunk 32 uses natural exponentials. BF16 requires fused L2 and beta
    sigmoid. FP32 on DAV_2201 uses normalized Q/K and activated beta.
    """

    if int(chunk_size) == 64 and return_intermediate_states and _modules()[0].is_grad_enabled():
        raise RuntimeError(
            "npu_chunk_gated_delta_rule_fwd: return_intermediate_states requires "
            "torch.no_grad() or torch.inference_mode().")

    if use_gate_in_kernel:
        if a_log is None:
            raise RuntimeError("npu_chunk_gated_delta_rule_fwd: a_log is required for raw gate.")
        if int(chunk_size) != 64:
            raise RuntimeError("npu_chunk_gated_delta_rule_fwd: raw gate requires chunk_size=64.")
    elif a_log is not None or dt_bias is not None:
        raise RuntimeError("npu_chunk_gated_delta_rule_fwd: a_log and dt_bias require raw gate.")
    if int(chunk_size) in (16, 32) and q.dtype == _modules()[0].float32:
        if (use_exp2 or use_qk_l2norm_in_kernel or use_beta_sigmoid_in_kernel
                or allow_neg_eigval or state_v_first or return_intermediate_states
                or cu_seqlens is not None or chunk_indices is not None):
            raise RuntimeError(
                "FP32 C16/C32 requires fixed-length K-first inputs, natural exp, "
                "pre-normalized Q/K and activated beta without intermediate states.")
        if q.shape[-1] != 32 or v.shape[-1] != 32:
            raise RuntimeError("FP32 C16/C32 requires K=V=32.")
    elif int(chunk_size) in (16, 32):
        if (bool(use_exp2) or not bool(use_qk_l2norm_in_kernel)
                or not bool(use_beta_sigmoid_in_kernel)):
            raise RuntimeError(
                "npu_chunk_gated_delta_rule_fwd: chunk_size=16/32 requires "
                "use_exp2=False, use_qk_l2norm_in_kernel=True and "
                "use_beta_sigmoid_in_kernel=True.")
        if int(v.shape[-1]) != 128:
            raise RuntimeError(
                "npu_chunk_gated_delta_rule_fwd: chunk_size=16/32 requires V=128.")
        torch = _modules()[0]
        if initial_state is not None and initial_state.dtype not in (
                torch.bfloat16, torch.float32):
            raise RuntimeError(
                "npu_chunk_gated_delta_rule_fwd: chunk_size=16/32 initial_state "
                "must be bfloat16 or float32.")
    original_state = initial_state
    live, sequence_count = None, 0
    if chunk_size == 64:
        cu_seqlens, chunk_indices, live, sequence_count = _compact_gdn_packed_fp16(
            q, cu_seqlens, chunk_indices, chunk_size)
        if live is not None:
            initial_state = _select_gdn_packed_state(initial_state, live, sequence_count)
    if scale is None:
        scale = float(k.shape[-1]) ** -0.5
    # DAV_2201 Cube and Vector buffers require a 32-byte feature stride.
    # Pad only unaligned heads, keeping the scale and the public tensor shapes
    # tied to the original dimension.
    logical_dim = int(k.shape[-1]) if getattr(k, "ndim", 0) == 4 else 0
    native_fp32 = logical_dim in (32, 60, 64, 100) and q.dtype == _modules()[0].float32
    aligned_dim = {60: 64, 100: 128}.get(logical_dim)
    uses_prepare_feature = (use_qk_l2norm_in_kernel or use_beta_sigmoid_in_kernel
                            or use_gate_in_kernel or return_intermediate_states)
    if (uses_prepare_feature or native_fp32) and logical_dim in (32, 60, 64, 100):
        # DAV_2201 Prepare consumes 128 feature columns; padding adds zero feature tails.
        aligned_dim = 128
    if chunk_size == 64 and cu_seqlens is not None:
        cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
        if chunk_indices is None:
            chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    original_q, original_k = q, k
    transpose_state = False
    if (
        (aligned_dim is not None or (state_v_first and logical_dim in (32, 64, 128)))
        and chunk_size == 64 and q.shape == k.shape
        and v.ndim == 4 and v.shape[-1] == logical_dim and q.device.type == "npu"
        and not use_exp2
        and (initial_state is None or initial_state.shape[-2:] == (logical_dim, logical_dim))
    ):
        torch = _modules()[0]
        device_name = str(torch.npu.get_device_name(q.device))
        if device_name.startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
            # The BF16 K128 path already handles V-first in the native three-stage route.
            transpose_state = state_v_first and (
                q.dtype == torch.float16 or (q.dtype == torch.bfloat16 and logical_dim != 128)
            )
            if transpose_state and cu_seqlens is not None:
                cu_seqlens = tuple(cu_seqlens)
                if any(start == end for start, end in zip(cu_seqlens, cu_seqlens[1:])):
                    raise RuntimeError("V-first C64 forward requires non-empty packed sequences.")
            if transpose_state and initial_state is not None:
                initial_state = initial_state.transpose(-1, -2)
            if aligned_dim is not None and (not state_v_first or transpose_state or native_fp32):
                pad = aligned_dim - logical_dim
                q, k, v = (
                    torch.nn.functional.pad(x, (0, pad)) for x in (q, k, v)
                )
                if initial_state is not None:
                    initial_state = torch.nn.functional.pad(initial_state, (0, pad, 0, pad))
            elif transpose_state and initial_state is not None:
                initial_state = initial_state.contiguous()
    gate_inputs = (a_log, dt_bias) if use_gate_in_kernel else ()
    if transpose_state:
        state_v_first = False
    outputs = _op("npu_chunk_gated_delta_rule_fwd")(
        q, k, v, g, beta, initial_state,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_chunk_gated_delta_rule_fwd", "layout", layout),
        float(scale), chunk_size, bool(use_exp2),
        bool(use_qk_l2norm_in_kernel),
        bool(use_beta_sigmoid_in_kernel), bool(allow_neg_eigval),
        bool(disable_recompute), bool(output_final_state),
        bool(return_intermediate_states), bool(state_v_first),
        _current_stream_ptr(), *gate_inputs,
    )
    if q is original_q and not transpose_state and live is None:
        return outputs
    o, ht, g_cumsum, a, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd = outputs
    if q is not original_q:
        o = o[..., :logical_dim].contiguous()
        if ht is not None:
            ht = ht[..., :logical_dim, :logical_dim]
        if h is not None:
            h = h[..., :logical_dim, :logical_dim]
        if q_hat is not None:
            q_hat = q_hat[..., :logical_dim].contiguous() if use_qk_l2norm_in_kernel else original_q
        if k_hat is not None:
            k_hat = k_hat[..., :logical_dim].contiguous() if use_qk_l2norm_in_kernel else original_k
    if ht is not None:
        if transpose_state:
            ht = ht.transpose(-1, -2)
        ht = ht.contiguous()
    ht = _restore_gdn_packed_state(ht, original_state, live, sequence_count)
    if h is not None:
        if transpose_state:
            h = h.transpose(-1, -2)
        h = h.contiguous()
    return o, ht, g_cumsum, a, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd



def npu_solve_tri(x, *, cu_seqlens=None, chunk_indices=None, layout="bsnd"):
    """Solve the chunked lower-triangular system.

    The reference densifies `x` before the launch, so the same thing happens
    here: the kernel reads it as a contiguous block.

    ``layout`` is forwarded to the adapter as an enum code; ``bsnd``/``bnsd``
    and the packed ``tnd`` spelling all reach the operator.  The 3D packed path
    is part of the published contract and is covered by
    ``torch_custom/fla_npu/test/test_npu_solve_tri_tnd.py``, which calls this
    wrapper with ``layout="tnd"`` plus ``cu_seqlens``/``chunk_indices``.

    ``ntd`` is left unguarded to stay behaviour-identical with the reference:
    the adapter passes it through and any rejection is the operator's, not this
    wrapper's.
    """

    layout = str(layout)
    return _op("npu_solve_tri")(
        x.contiguous(), _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_solve_tri", "layout", layout),
        _current_stream_ptr(),
    )


def npu_chunk_gated_delta_rule_fwd_prepare(
        q, k, v, g, beta, chunk_size=64, *, use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False, use_exp2=False, a_log=None, dt_bias=None,
        cu_seqlens=None, chunk_indices=None, output_a=True):
    """Phase-6 prefill preparation: normalized q/k, beta and the WY tensors.

    `beta_out` has to be a real tensor either way, so when the kernel is not
    asked to sigmoid it the reference returns a float32 copy of `beta` -- the
    same conversion happens here.
    """

    # fused gate: a_log is required; dt_bias is optional but only with a_log.
    # The C++ adapter already forwards a_log/dt_bias into aclnn when the flag
    # is set.  Kernel/tiling reject use_gate without a_log.
    if use_gate_in_kernel:
        if a_log is None:
            raise RuntimeError(
                "npu_chunk_gated_delta_rule_fwd_prepare: a_log is required "
                "when use_gate_in_kernel=True.")
    elif a_log is not None or dt_bias is not None:
        raise RuntimeError(
            "npu_chunk_gated_delta_rule_fwd_prepare: a_log and dt_bias "
            "require use_gate_in_kernel=True.")
    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    (q_hat, k_hat, q_rstd, k_rstd, beta_out, g_cumsum, w, u, a) = _op(
        "npu_chunk_gated_delta_rule_fwd_prepare")(
            q, k, v, g, beta,
            a_log if use_gate_in_kernel else None,
            dt_bias if use_gate_in_kernel else None,
            _host_ints(cu_seqlens), _host_ints(chunk_indices),
            chunk_size, bool(use_qk_l2norm_in_kernel),
            bool(use_gate_in_kernel), bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval), bool(use_exp2), bool(output_a),
            _current_stream_ptr())
    if beta_out is None:
        import torch

        beta_out = beta.to(dtype=torch.float32)
    return q_hat, k_hat, q_rstd, k_rstd, beta_out, g_cumsum, w, u, a


def _chunk_gated_delta_rule_bwd_finalize_arch22(
        q, k, v, v_new, do, du, g, beta, h, dh, a, *, q_rstd=None,
        k_rstd=None, beta_raw=None, cu_seqlens=None, chunk_indices=None,
        scale=None, chunk_size=64, use_qk_l2_norm_in_kernel=False,
        use_beta_sigmoid_in_kernel=False, use_gate_in_kernel=False,
        state_v_first=False, use_exp2=True):
    """Launch the A2/A3 finalize through the stable ABI."""

    if use_gate_in_kernel:
        raise RuntimeError(
            "npu_chunk_gated_delta_rule_bwd_finalize: use_gate_in_kernel only "
            "supports False.")
    if scale is None:
        scale = 1.0 / (128.0 ** 0.5)
    return _op("npu_chunk_gated_delta_rule_bwd_finalize")(
        q, k, v, v_new, do, du, g, beta, h, dh, a,
        q_rstd, k_rstd, beta_raw,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        float(scale), chunk_size, bool(use_qk_l2_norm_in_kernel),
        bool(use_beta_sigmoid_in_kernel), bool(use_gate_in_kernel),
        bool(state_v_first), bool(use_exp2),
        _current_stream_ptr(),
    )


def npu_chunk_gated_delta_rule_bwd_finalize(
        q, k, v, v_new, do, du, g, beta, h, dh, a, *, q_rstd=None,
        k_rstd=None, beta_raw=None, cu_seqlens=None, chunk_indices=None,
        scale=None, chunk_size=64, use_qk_l2_norm_in_kernel=False,
        use_beta_sigmoid_in_kernel=False, use_gate_in_kernel=False,
        state_v_first=False, use_exp2=True):
    """Dispatch A2/A3 explicitly and preserve the Ascend950 finalize path."""

    import torch

    device_index = q.device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    device_name = torch.npu.get_device_name(device_index)
    if device_name.startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        return _chunk_gated_delta_rule_bwd_finalize_arch22(
            q, k, v, v_new, do, du, g, beta, h, dh, a,
            q_rstd=q_rstd, k_rstd=k_rstd, beta_raw=beta_raw,
            cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
            scale=scale, chunk_size=chunk_size,
            use_qk_l2_norm_in_kernel=use_qk_l2_norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            state_v_first=state_v_first, use_exp2=use_exp2,
        )
    if not device_name.startswith("Ascend950"):
        raise RuntimeError(
            "npu_chunk_gated_delta_rule_bwd_finalize only supports Ascend "
            f"950, got {device_name}.")
    if use_gate_in_kernel:
        raise RuntimeError(
            "npu_chunk_gated_delta_rule_bwd_finalize: use_gate_in_kernel only "
            "supports False.")
    if scale is None:
        scale = 1.0 / (128.0 ** 0.5)
    return _op("npu_chunk_gated_delta_rule_bwd_finalize")(
        q, k, v, v_new, do, du, g, beta, h, dh, a,
        q_rstd, k_rstd, beta_raw,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        float(scale), chunk_size, bool(use_qk_l2_norm_in_kernel),
        bool(use_beta_sigmoid_in_kernel), bool(use_gate_in_kernel),
        bool(state_v_first), bool(use_exp2),
        _current_stream_ptr(),
    )


def npu_chunk_gated_delta_rule_bwd(
        q, k, v, g, beta, A, d_o, scale, *, chunk_size=64, cu_seqlens=None,
        chunk_indices=None, initial_state=None, dht=None, q_rstd=None,
        k_rstd=None, beta_raw=None, use_exp2=False,
        use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
        return_intermediate_states=False, state_v_first=False, a_log=None,
        dt_bias=None, g_raw=None, layout="BNSD"):
    """The composite GDN backward, in one aclnn call.

    On DAV_2201, BF16/FP16/FP32 C64 calls with K=V=32/60/64/100 use a
    zero-extended feature axis. The forward A cache remains [B,Hv,T,64].

    Returns `(dq, dk, dv, d_beta, d_g, dh0, d_a_log, d_dt_bias)`; the last two
    are returned for raw gate when their inputs are present. Raw gate takes FP32
    cumulative `g` from forward and the original logits in `g_raw`.
    `return_intermediate_states` has no effect.
    With fused beta sigmoid, pass the forward's effective beta cache as
    `beta` and the original logits as `beta_raw`. On DAV_2201 C64 the FP32
    cache can be paired with logits of the Q dtype. `d_beta` follows the
    original logits' dtype. The cache already includes
    the scale selected in forward. `allow_neg_eigval` is accepted for
    compatibility and has no effect in backward.
    """
    if use_gate_in_kernel:
        if g_raw is None or a_log is None:
            raise RuntimeError("npu_chunk_gated_delta_rule_bwd: raw gate requires g_raw and a_log.")
    elif any(x is not None for x in (g_raw, a_log, dt_bias)):
        raise RuntimeError("npu_chunk_gated_delta_rule_bwd: gate inputs require use_gate_in_kernel.")
    cu_seqlens, chunk_indices = _normalize_chunk_metadata(cu_seqlens, chunk_indices)
    original_dht = dht
    live, sequence_count = None, 0
    if chunk_size == 64:
        cu_seqlens, chunk_indices, live, sequence_count = _compact_gdn_packed_fp16(
            q, cu_seqlens, chunk_indices, chunk_size)
        if live is not None:
            initial_state = _select_gdn_packed_state(initial_state, live, sequence_count)
            dht = _select_gdn_packed_state(dht, live, sequence_count)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    logical_dim = k.shape[-1] if getattr(k, "ndim", 0) == 4 else 0
    aligned = False
    transpose_state = False
    if (
        (logical_dim in (32, 60, 64, 100) or (state_v_first and logical_dim == 128))
        and chunk_size == 64
        and q.ndim == v.ndim == d_o.ndim == 4
        and layout in ("BSND", "BNSD", "TND", "NTD")
        and q.device.type == "npu"
    ):
        torch = _modules()[0]
        supported = (
            q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and q.dtype == k.dtype == v.dtype == d_o.dtype == A.dtype
            and str(torch.npu.get_device_name(q.device)).startswith(
                ("Ascend910B", "Ascend910C", "Ascend910_93"))
        )
        aligned = supported and logical_dim != 128
        mixed_bf16_state = q.dtype == torch.bfloat16 and any(
            state is not None and state.dtype == torch.float32 for state in (initial_state, dht)
        )
        transpose_state = supported and state_v_first and (
            aligned or mixed_bf16_state or q.dtype in (torch.float16, torch.float32)
        )
    if aligned or transpose_state:
        if (q.shape != k.shape or v.shape[-1] != logical_dim or d_o.shape[-1] != logical_dim
                or any(x is not None and x.shape[-2:] != (logical_dim, logical_dim)
                       for x in (initial_state, dht))):
            raise RuntimeError("GDN backward requires matching Q/K/V widths, d_o width and state axes")
    if transpose_state:
        if initial_state is not None:
            initial_state = initial_state.transpose(-1, -2)
        if dht is not None:
            dht = dht.transpose(-1, -2)
    if aligned:
        # Keep A and the gate cache on their original token axes. Zero feature
        # tails contribute neither to the Cube reductions nor to gate gradients.
        pad = 128 - logical_dim
        q, k, v, d_o = (torch.nn.functional.pad(x, (0, pad)) for x in (q, k, v, d_o))
        if initial_state is not None:
            initial_state = torch.nn.functional.pad(initial_state, (0, pad, 0, pad))
        if dht is not None:
            dht = torch.nn.functional.pad(dht, (0, pad, 0, pad))
    if transpose_state:
        state_v_first = False
    outputs = _op("npu_chunk_gated_delta_rule_bwd")(
        q, k, v, g, beta, A, d_o, initial_state, dht, q_rstd, k_rstd,
        beta_raw, a_log, dt_bias,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        _char_code("npu_chunk_gated_delta_rule_bwd", "layout", layout),
        float(scale), chunk_size, bool(use_exp2), bool(use_gate_in_kernel),
        bool(use_qk_l2norm_in_kernel), bool(use_beta_sigmoid_in_kernel),
        bool(state_v_first),
        _current_stream_ptr(), *((g_raw,) if use_gate_in_kernel else ()),
    )
    if not (aligned or transpose_state or live is not None):
        return outputs
    dq, dk, dv, d_beta, d_g, dh0, d_a_log, d_dt_bias = outputs
    if aligned:
        dq, dk, dv = (x[..., :logical_dim].contiguous() for x in (dq, dk, dv))
        if dh0 is not None:
            dh0 = dh0[..., :logical_dim, :logical_dim]
    if dh0 is not None:
        if transpose_state:
            dh0 = dh0.transpose(-1, -2)
        dh0 = dh0.contiguous()
    dh0 = _restore_gdn_packed_state(dh0, original_dht, live, sequence_count)
    return dq, dk, dv, d_beta, d_g, dh0, d_a_log, d_dt_bias


def _kda_bwd_single_launch(q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h,
                           d_o, raw_g, A_log, dt_bias, scale, chunk_size,
                           safe_gate, lower_bound, use_gate_in_kernel,
                           cu_seqlens=None, chunk_indices=None):
    """One fused call on the tensors it is given, dense or packed.

    Packed (rank-3) inputs must carry the varlen metadata: the aclnn entry
    rejects rank-3 `q` without `cu_seqlens`/`chunk_indices`, and the fused
    tiling derives the chunk count from them.  Dense inputs pass both as None.
    """

    return _op("npu_chunk_kda_bwd")(
        q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o, raw_g, A_log,
        dt_bias,
        _host_ints(cu_seqlens), _host_ints(chunk_indices),
        float(scale), int(chunk_size), bool(safe_gate),
        bool(use_gate_in_kernel), float(lower_bound),
        True,  # disable_recompute is the only supported spelling
        True,  # use_exp2 likewise
        False,  # state_v_first likewise
        False, None, None, None,  # legacy implementation, no norm/beta cache
        3 if cu_seqlens is not None else 1,
        False, False,
        _current_stream_ptr(),
    )


def _kda_bwd_optimized_launch(args):
    return _kda_bwd_arch22_launch(args, optimized=True)


def _kda_bwd_arch22_launch(args, optimized=False):
    """Share argument assembly; select original L2 on A2/A3 or V2 on A5."""
    import torch
    from ._kda_policy import _prepare_kda_bwd_arch22, _prepare_kda_bwd_optimized

    args = dict(args)
    for _cname in ("q", "k", "v", "d_o", "beta", "raw_g"):
        _ct = args.get(_cname)
        if isinstance(_ct, torch.Tensor) and not _ct.is_contiguous():
            args[_cname] = _ct.contiguous()
    # Step 1: Auto-cast non-FP32 A_log / dt_bias to FP32 and cast grads back.
    a_log_orig_dtype = (
        args["A_log"].dtype if isinstance(args.get("A_log"), torch.Tensor) else None
    )
    dt_bias_orig_dtype = (
        args["dt_bias"].dtype if isinstance(args.get("dt_bias"), torch.Tensor) else None
    )
    if a_log_orig_dtype is not None and a_log_orig_dtype != torch.float32:
        args["A_log"] = args["A_log"].float()
    if dt_bias_orig_dtype is not None and dt_bias_orig_dtype != torch.float32:
        args["dt_bias"] = args["dt_bias"].float()

    # Step 2: Reserved trailing capacity (cu_seqlens[-1] < T_buf).
    cu_in = args.get("cu_seqlens")
    if not optimized and cu_in is not None and isinstance(args.get("d_o"), torch.Tensor):
        layout = args["layout"]
        q_t = args["q"]
        rank3 = q_t.ndim == 3
        head_t_axis = 1 if rank3 else 2
        tok_t_axis = 0 if rank3 else 1
        qkv_t_axis = (0 if layout == "TND" else 1) if rank3 else (1 if layout == "BSND" else 2)
        q_t_axis = head_t_axis if args.get("q_rstd") is not None else qkv_t_axis
        k_t_axis = head_t_axis if args.get("k_rstd") is not None else qkv_t_axis
        t_buf = int(args["d_o"].shape[tok_t_axis])
        valid_t = _kda_extract_cu_last(cu_in)
        if valid_t is not None and 0 <= valid_t < t_buf:
            if valid_t == 0:
                dq_shape = list(args["v"].shape)
                head_axis = (1 if layout == "TND" else 0) if rank3 else (2 if layout == "BSND" else 1)
                q_head_axis = (0 if rank3 else 1) if args.get("q_rstd") is not None else head_axis
                dq_shape[head_axis] = int(args["q"].shape[q_head_axis])
                dq_shape[-1] = int(args["q"].shape[-1])
                dq_z = torch.zeros(dq_shape, dtype=args["v"].dtype, device=args["v"].device)
                dk_z = torch.zeros(dq_shape, dtype=args["v"].dtype, device=args["v"].device)
                dv_z = torch.zeros_like(args["v"])
                db_z = torch.zeros_like(args["beta"])
                dg_dtype = args["raw_g"].dtype if args.get("raw_g") is not None else torch.float32
                dg_shape = (*args["beta"].shape, int(args["q"].shape[-1]))
                dg_z = torch.zeros(dg_shape, dtype=dg_dtype, device=args["v"].device)
                init_t = args.get("initial_state")
                dht_t = args.get("dht")
                if init_t is not None:
                    dh0_z = dht_t.clone() if dht_t is not None else torch.zeros_like(init_t)
                else:
                    dh0_z = None
                dA_z = (
                    torch.zeros_like(args["A_log"], dtype=a_log_orig_dtype or torch.float32)
                    if args.get("A_log") is not None else None
                )
                dbias_z = (
                    torch.zeros_like(args["dt_bias"], dtype=dt_bias_orig_dtype or torch.float32)
                    if args.get("dt_bias") is not None else None
                )
                return dq_z, dk_z, dv_z, db_z, dg_z, dh0_z, dA_z, dbias_z
            sub = dict(args)
            sub["q"] = _kda_slice_axis(args["q"], q_t_axis, valid_t)
            sub["k"] = _kda_slice_axis(args["k"], k_t_axis, valid_t)
            sub["v"] = _kda_slice_axis(args["v"], qkv_t_axis, valid_t)
            for name in ("d_o", "raw_g", "beta"):
                sub[name] = _kda_slice_axis(args.get(name), tok_t_axis, valid_t)
            for name in ("gk", "Aqk", "Akk", "w", "qg", "kg", "v_new", "q_rstd", "k_rstd", "beta_eff"):
                sub[name] = _kda_slice_axis(args.get(name), head_t_axis, valid_t)
            prev_rc = _KDA_RESET_CHECKED[0]
            _KDA_RESET_CHECKED[0] = True
            try:
                dq, dk, dv, db, dg, dh0, dA, dbias = _kda_bwd_arch22_launch(sub, optimized=optimized)
            finally:
                _KDA_RESET_CHECKED[0] = prev_rc
            dq = _kda_zero_pad_axis(dq, qkv_t_axis, t_buf)
            dk = _kda_zero_pad_axis(dk, qkv_t_axis, t_buf)
            dv = _kda_zero_pad_axis(dv, qkv_t_axis, t_buf)
            db = _kda_zero_pad_axis(db, tok_t_axis, t_buf)
            dg = _kda_zero_pad_axis(dg, tok_t_axis, t_buf)
            if dA is not None and a_log_orig_dtype is not None and dA.dtype != a_log_orig_dtype:
                dA = dA.to(a_log_orig_dtype)
            if dbias is not None and dt_bias_orig_dtype is not None and dbias.dtype != dt_bias_orig_dtype:
                dbias = dbias.to(dt_bias_orig_dtype)
            return dq, dk, dv, db, dg, dh0, dA, dbias

    # Step 3: Stateless FP32 gate = -inf hard reset reconstruction from gk.
    gk_t = args.get("gk")
    if (not _KDA_RESET_CHECKED[0] and not optimized and cu_in is None
            and not bool(args.get("use_gate_in_kernel", True))
            and isinstance(gk_t, torch.Tensor) and gk_t.ndim == 4
            and gk_t.dtype == torch.float32
            and bool(torch.isneginf(gk_t).any().item())):
        B, HV, T, K = gk_t.shape
        q_t = args["q"]
        HK = int(q_t.shape[1 if args.get("q_rstd") is not None else 2])
        V = int(args["v"].shape[-1])
        reset_hm = torch.isneginf(gk_t)
        bt_reset = reset_hm.any(dim=(1, 3))
        if not bool((reset_hm == bt_reset.unsqueeze(1).unsqueeze(-1)).all().item()):
            raise ValueError(
                "npu_chunk_kda_bwd: -inf gate reset must be uniform across heads and K channels per token"
            )
        plan = _kda_build_gate_reset_plan(bt_reset, B, T)

        def _flatten_hm(t):
            if t is None:
                return None
            h_dim = t.shape[1]
            tail = t.shape[3:]
            return t.permute(1, 0, 2, *range(3, 3 + len(tail))).reshape(1, h_dim, B * T, *tail).contiguous()

        sub = dict(args)
        sub["q"] = _flatten_hm(args["q"]) if args.get("q_rstd") is not None else args["q"].reshape(1, B * T, HK, K).contiguous()
        sub["k"] = _flatten_hm(args["k"]) if args.get("k_rstd") is not None else args["k"].reshape(1, B * T, HK, K).contiguous()
        sub["v"] = args["v"].reshape(1, B * T, HV, V).contiguous()
        sub["d_o"] = args["d_o"].reshape(1, B * T, HV, V).contiguous()
        sub["beta"] = args["beta"].reshape(1, B * T, HV).contiguous()
        if args.get("raw_g") is not None:
            rg = args["raw_g"].reshape(1, B * T, HV, K)
            if plan["reset_flat_indices"]:
                rg = torch.where(bt_reset.reshape(1, B * T, 1, 1), 0.0, rg)
            elif not rg.is_contiguous():
                rg = rg.contiguous()
            sub["raw_g"] = rg
        gk_flat = _flatten_hm(gk_t)
        if plan["reset_flat_indices"]:
            gk_flat = torch.where(bt_reset.reshape(1, 1, B * T, 1), 0.0, gk_flat)
        sub["gk"] = gk_flat
        for name in ("Aqk", "Akk", "w", "qg", "kg", "v_new", "q_rstd", "k_rstd", "beta_eff"):
            sub[name] = _flatten_hm(args.get(name))
        init_orig = args.get("initial_state")
        if init_orig is not None:
            init_seg = torch.zeros((plan["num_segs"], *init_orig.shape[1:]), dtype=init_orig.dtype, device=init_orig.device)
            for b, s_id in enumerate(plan["first_seg"]):
                if s_id is not None:
                    init_seg[s_id].copy_(init_orig[b])
            sub["initial_state"] = init_seg
        dht_orig = args.get("dht")
        if dht_orig is not None:
            dht_seg = torch.zeros((plan["num_segs"], *dht_orig.shape[1:]), dtype=dht_orig.dtype, device=dht_orig.device)
            for b, s_id in enumerate(plan["last_seg"]):
                dht_seg[s_id].copy_(dht_orig[b])
            sub["dht"] = dht_seg
        sub["cu_seqlens"] = plan["cu_list"]
        sub["chunk_indices"] = None
        dq, dk, dv, db, dg, dh0, dA, dbias = _kda_bwd_arch22_launch(sub, optimized=optimized)
        dq = dq.reshape(B, T, HK, K).contiguous()
        dk = dk.reshape(B, T, HK, K).contiguous()
        dv = dv.reshape(B, T, HV, V).contiguous()
        db = db.reshape(B, T, HV).contiguous()
        if dg is not None:
            if plan["reset_flat_indices"]:
                dg = torch.where(bt_reset.reshape(1, B * T, 1, 1), 0.0, dg)
            dg = dg.reshape(B, T, HV, K).contiguous()
        if dh0 is not None:
            dh0_out = torch.zeros((B, *dh0.shape[1:]), dtype=dh0.dtype, device=dh0.device)
            for b, s_id in enumerate(plan["first_seg"]):
                if s_id is not None:
                    dh0_out[b].copy_(dh0[s_id])
            dh0 = dh0_out
        return dq, dk, dv, db, dg, dh0, dA, dbias

    # Step 4: Fast BF16 C64 (128, 128) reuse for small KV / GQA / A_log=None / state_v_first,
    # plus general zero-padding for non-native (K, V) <= 128 on Arch22.
    kd, vd = int(args["q"].shape[-1]), int(args["v"].shape[-1])
    if not optimized and 1 <= kd <= 128 and 1 <= vd <= 128:
        state_v_first = bool(args.get("state_v_first", False))
        rank3 = args["v"].ndim == 3
        layout = args["layout"]
        tm_layout = layout in ("BSND", "TND")
        head_axis = (1 if layout == "TND" else 0) if rank3 else (2 if layout == "BSND" else 1)
        head_hm_axis = 0 if rank3 else 1
        has_norm = args.get("q_rstd") is not None
        q_head_axis = head_hm_axis if has_norm else head_axis
        hk = int(args["q"].shape[q_head_axis])
        hv = int(args["v"].shape[head_axis])
        raw_g_t = args.get("raw_g")
        beta_t = args["beta"]
        lb_val = float(-5.0 if args.get("lower_bound") is None else args["lower_bound"])
        fast128_ok = (
            args["v"].dtype == torch.bfloat16
            and args["Aqk"].dtype == torch.bfloat16
            and int(args.get("chunk_size", 64)) == 64
            and beta_t.dtype in (torch.bfloat16, torch.float32)
            and (raw_g_t is None or raw_g_t.dtype in (torch.bfloat16, torch.float32))
            and bool(args.get("use_gate_in_kernel", True))
            and bool(args.get("safe_gate", True))
            and -5.0 <= lb_val < 0.0
            and bool(args.get("use_exp2", True))
            and not bool(args.get("use_beta_sigmoid_in_kernel", False))
            and not bool(args.get("allow_neg_eigval", False))
            and hk > 0 and hv >= hk and hv % hk == 0
        )
        need_fast128 = fast128_ok and (
            kd != 128 or vd != 128 or hk != hv
            or args.get("A_log") is None or state_v_first
        )
        need_general_pad = not need_fast128 and (kd, vd) not in _KDA_ARCH22_NATIVE_KV
        if need_fast128 or need_general_pad:
            from torch.nn.functional import pad
            target = 128 if need_fast128 else (64 if max(kd, vd) <= 64 else (100 if max(kd, vd) <= 100 else 128))
            g_rep = (hv // hk) if need_fast128 else 1
            dummy_a_log = need_fast128 and args.get("A_log") is None
            absorb_svf = need_fast128 and state_v_first
            rows, cols = (vd, kd) if state_v_first else (kd, vd)
            orig_bias_shape = None if args.get("dt_bias") is None else args["dt_bias"].shape
            sub = dict(args)
            q_hat_orig = args["q"]
            k_hat_orig = args["k"]
            q_rstd_orig = args.get("q_rstd")
            k_rstd_orig = args.get("k_rstd")
            if dummy_a_log:
                sub["A_log"] = torch.zeros(hv, dtype=torch.float32, device=args["v"].device)
            if absorb_svf:
                sub["state_v_first"] = False
                for st_name in ("h", "initial_state", "dht"):
                    if sub.get(st_name) is not None:
                        sub[st_name] = sub[st_name].transpose(-1, -2).contiguous()
                rows, cols = kd, vd
            if g_rep > 1:
                def _bwd_rep_pad(x):
                    src = x.transpose(-3, -2) if (has_norm and tm_layout) else x
                    sh = list(src.shape)
                    sh[head_axis:head_axis + 1] = [hk, g_rep]
                    sh[-1] = target
                    out = torch.zeros(
                        sh, dtype=torch.bfloat16 if need_fast128 else x.dtype, device=x.device
                    )
                    out[..., :kd].copy_(src.unsqueeze(head_axis + 1))
                    sh_flat = list(src.shape)
                    sh_flat[head_axis] = hv
                    sh_flat[-1] = target
                    return out.view(sh_flat)

                sub["q"] = _bwd_rep_pad(sub["q"])
                sub["k"] = _bwd_rep_pad(sub["k"])
                if has_norm:
                    sub["q_rstd"] = None
                    sub["k_rstd"] = None
            elif need_fast128:
                if sub["q"].dtype != torch.bfloat16:
                    sub["q"] = sub["q"].to(torch.bfloat16)
                if sub["k"].dtype != torch.bfloat16:
                    sub["k"] = sub["k"].to(torch.bfloat16)
            if kd != target:
                pad_k_names = ("gk", "w", "qg", "kg", "raw_g") if g_rep > 1 else ("q", "k", "gk", "w", "qg", "kg", "raw_g")
                for name in pad_k_names:
                    if sub.get(name) is not None:
                        sub[name] = pad(sub[name], (0, target - kd))
                sub["dt_bias"] = _kda_pad_dt_bias(sub.get("dt_bias"), hv, kd, target)
            if vd != target:
                for name in ("v", "v_new", "d_o"):
                    if sub.get(name) is not None:
                        sub[name] = pad(sub[name], (0, target - vd))
            if rows != target or cols != target:
                for name in ("h", "initial_state", "dht"):
                    if sub.get(name) is not None:
                        sub[name] = pad(sub[name], (0, target - cols, 0, target - rows))
            prev_rc = _KDA_RESET_CHECKED[0]
            _KDA_RESET_CHECKED[0] = True
            try:
                dq, dk, dv, db, dg, dh0, dA, dbias = _kda_bwd_arch22_launch(sub, optimized=optimized)
            finally:
                _KDA_RESET_CHECKED[0] = prev_rc
            if kd != target:
                if g_rep == 1:
                    dq = None if dq is None else dq[..., :kd].contiguous()
                    dk = None if dk is None else dk[..., :kd].contiguous()
                else:
                    dq = None if dq is None else dq[..., :kd]
                    dk = None if dk is None else dk[..., :kd]
                dg = None if dg is None else dg[..., :kd].contiguous()
                if dbias is not None and orig_bias_shape is not None:
                    dbias = _kda_crop_dt_bias(dbias, orig_bias_shape, hv, kd, target)
            if vd != target:
                dv = None if dv is None else dv[..., :vd].contiguous()
            if g_rep > 1:
                v_dtype = args["v"].dtype

                def _reduce_gqa(grad, hat_orig, rstd_orig):
                    g_sum = grad.unflatten(head_axis, (hk, g_rep)).float().sum(dim=head_axis + 1)
                    if has_norm:
                        hat_f = (hat_orig.transpose(-3, -2) if tm_layout else hat_orig).float()
                        rstd_f = (rstd_orig.transpose(-2, -1) if tm_layout else rstd_orig).float().unsqueeze(-1)
                        dot = (g_sum * hat_f).sum(dim=-1, keepdim=True)
                        g_sum = (g_sum - dot * hat_f) * rstd_f
                    return g_sum.to(v_dtype)

                dq = _reduce_gqa(dq, q_hat_orig, q_rstd_orig)
                dk = _reduce_gqa(dk, k_hat_orig, k_rstd_orig)
            if dummy_a_log:
                dA = None
            if rows != target or cols != target:
                dh0 = None if dh0 is None else dh0[..., :rows, :cols].contiguous()
            if absorb_svf and dh0 is not None:
                dh0 = dh0.transpose(-1, -2).contiguous()
            if dA is not None and a_log_orig_dtype is not None and dA.dtype != a_log_orig_dtype:
                dA = dA.to(a_log_orig_dtype)
            if dbias is not None and dt_bias_orig_dtype is not None and dbias.dtype != dt_bias_orig_dtype:
                dbias = dbias.to(dt_bias_orig_dtype)
            return dq, dk, dv, db, dg, dh0, dA, dbias

    bias_shape = None if args["dt_bias"] is None else args["dt_bias"].shape
    a = (_prepare_kda_bwd_optimized if optimized else _prepare_kda_bwd_arch22)(args)
    cu_arg = a["cu_seqlens"]
    ci_arg = a["chunk_indices"]
    use_device_varlen = (
        not optimized
        and a["chunk_size"] == 32
        and cu_arg is not None
        and hasattr(cu_arg, "device")
        and cu_arg.device.type != "cpu"
    )
    if not use_device_varlen:
        cu_arg = _host_ints(cu_arg)
        if cu_arg is not None and ci_arg is None:
            ci_arg = _canonical_chunk_indices(cu_arg, a["chunk_size"])
        ci_arg = _host_ints(ci_arg)
    outputs = _op("npu_chunk_kda_bwd")(
        a["q"], a["k"], a["v"], a["beta"], a["gk"], a["Aqk"], a["Akk"],
        a["w"], a["qg"], a["kg"], a["v_new"], a["h"], a["d_o"],
        a["raw_g"], a["A_log"], a["dt_bias"],
        cu_arg, ci_arg,
        a["scale"], a["chunk_size"], a["safe_gate"], a["use_gate_in_kernel"],
        a["lower_bound"], a["disable_recompute"], a["use_exp2"], a["state_v_first"],
        optimized, a["q_rstd"], a["k_rstd"], a["beta_eff"],
        _char_code("npu_chunk_kda_bwd", "layout", a["layout"]),
        a["use_beta_sigmoid_in_kernel"], a["allow_neg_eigval"],
        _current_stream_ptr(), a["initial_state"], a["dht"],
    )
    if bias_shape is not None:
        outputs = (*outputs[:-1], outputs[-1].view(bias_shape))
    dq, dk, dv, db, dg, dh0, dA, dbias = outputs
    if dA is not None and a_log_orig_dtype is not None and dA.dtype != a_log_orig_dtype:
        dA = dA.to(a_log_orig_dtype)
    if dbias is not None and dt_bias_orig_dtype is not None and dbias.dtype != dt_bias_orig_dtype:
        dbias = dbias.to(dt_bias_orig_dtype)
    return dq, dk, dv, db, dg, dh0, dA, dbias


def npu_chunk_kda_bwd(q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o,
                      scale, *, raw_g=None, A_log=None, dt_bias=None,
                      initial_state=None, dht=None, cu_seqlens=None,
                      chunk_indices=None, chunk_size=64, safe_gate=True,
                      lower_bound=-5.0, use_gate_in_kernel=True,
                      disable_recompute=True, use_exp2=True,
                      state_v_first=False, implementation="auto",
                      q_rstd=None, k_rstd=None, layout="BNSD", use_beta_sigmoid_in_kernel=False,
                      allow_neg_eigval=False, beta_eff=None):
    """Return (dq, dk, dv, db, dg, dh0, dA, dbias), on A2/A3 and A5 V2.

    layout controls q/k/v and dq/dk/dv (BNSD/BSND/NTD/TND).
    With q_rstd/k_rstd, q/k are saved head-major normalized tensors.
    do/raw_g/beta and dg/db are always token-major. With fused sigmoid,
    beta is original logits and beta_eff is required FP32 head-major cache.
    Without fused sigmoid beta is effective beta and beta_eff must be None.
    A5 V2 reserves fused sigmoid: beta_eff=None and both sigmoid flags False.
    All saved Token caches are head-major. 4D varlen calls require B=1.
    dg/db follow raw_g/beta dtypes; A_log/dt_bias and dA/dbias are FP32.
    """

    import torch

    from ._parameters import optional_bool as _optional_bool
    from ._kda_policy import (
        _select_kda_bwd_optimized, _is_kda_bwd_arch22, _validate_kda_bwd_a5_options,
    )

    use_gate_in_kernel = _optional_bool(use_gate_in_kernel, True)
    arch22 = _is_kda_bwd_arch22(q)
    allow_gate_off = (
        arch22 and getattr(q, "ndim", 0) in (3, 4)
        and getattr(v, "ndim", 0) == q.ndim
        and ((q.shape[-1] == v.shape[-1] and q.shape[-1] in (64, 128, 256))
             or (q.shape[-1], v.shape[-1]) in _KDA_FWD_PAD_DIM
             or (1 <= q.shape[-1] <= 128 and 1 <= v.shape[-1] <= 128))
    )
    if not use_gate_in_kernel and not allow_gate_off:
        raise ValueError("npu_chunk_kda_bwd: use_gate_in_kernel must be True.")

    if arch22:
        return _kda_bwd_arch22_launch(locals())
    _validate_kda_bwd_a5_options(locals())
    if _select_kda_bwd_optimized(
            implementation, q_rstd, k_rstd,
            _optional_bool(disable_recompute, True)):
        return _kda_bwd_optimized_launch(locals())

    chunk_size = int(chunk_size)
    # The flags below are *reserved but not implemented* by this operator.  The
    # reference refuses them in Python, and the adapter hard-codes the supported
    # values, so accepting them here would silently ignore the caller's request
    # instead of reporting it.
    if not disable_recompute:
        raise RuntimeError(
            "npu_chunk_kda_bwd: disable_recompute=false is reserved but not "
            "supported.")
    if not use_exp2:
        raise RuntimeError(
            "npu_chunk_kda_bwd: use_exp2=false is reserved but not supported.")
    if state_v_first:
        raise RuntimeError(
            "npu_chunk_kda_bwd: state_v_first=true is reserved but not "
            "supported.")
    if initial_state is not None or dht is not None:
        raise RuntimeError(
            "npu_chunk_kda_bwd: initial_state and dht are not supported by the "
            "current fused backward.")
    if not safe_gate:
        raise RuntimeError(
            "npu_chunk_kda_bwd: safe_gate=False is reserved but not supported.")
    cu = None if cu_seqlens is None else tuple(int(x) for x in cu_seqlens)
    is_varlen = cu is not None
    if is_varlen:
        heads, seqlen = int(q.shape[0]), int(q.shape[1])
        value_dim = int(v.shape[2])
    else:
        batch, heads, seqlen, _ = q.shape
        value_dim = int(v.shape[3])
    indices = (None if chunk_indices is None
               else tuple(int(x) for x in chunk_indices))
    if indices is None and cu is not None:
        indices = _canonical_chunk_indices(cu, chunk_size)
    safe_gate = bool(safe_gate)
    lower_bound = -5.0 if lower_bound is None else float(lower_bound)
    scale = float(scale)
    launch = _kda_bwd_single_launch

    use_dense_varlen_fallback = is_varlen and value_dim == 256
    has_varlen_tail = is_varlen and any(
        (end - begin) % chunk_size != 0 for begin, end in zip(cu, cu[1:]))
    is_a2_device = False
    is_a3_device = False
    if use_dense_varlen_fallback or heads % 2 != 0 or has_varlen_tail:
        device_index = q.device.index
        if device_index is None:
            device_index = torch.npu.current_device()
        device_name = str(torch.npu.get_device_name(device_index))
        is_a2_device = device_name.startswith("Ascend910B")
        is_a3_device = "910_93" in device_name

    # 短尾 packed 序列的逐序列拆分按设备区分：A5 原生 packed 短尾会暴露 C-Intra
    # AIC/AIV 竞态，A2 上 fused packed 流水线对短尾也会留下陈旧/非有限值，两者
    # 继续拆分（A2 上 V=256 一并拆分）。A3 已实测直连 fused packed 与拆分路径的
    # 梯度逐位一致，直连可省掉约两倍的逐序列 dense 调用开销。设备名无法识别时
    # 保持保守策略（继续拆分）。
    if (is_a2_device and use_dense_varlen_fallback) or (
            has_varlen_tail and not is_a3_device):
        sequence_results = []
        chunk_begin = 0
        for token_begin, token_end in zip(cu, cu[1:]):
            sequence_length = token_end - token_begin
            if sequence_length == 0:
                continue
            sequence_chunks = (sequence_length + chunk_size - 1) // chunk_size

            def dense_slice(tensor):
                if tensor is None:
                    return None
                return tensor.narrow(1, token_begin, sequence_length) \
                    .unsqueeze(0).contiguous()

            sequence_results.append(npu_chunk_kda_bwd(
                dense_slice(q), dense_slice(k), dense_slice(v),
                dense_slice(beta), dense_slice(gk), dense_slice(Aqk),
                dense_slice(Akk), dense_slice(w), dense_slice(qg),
                dense_slice(kg), dense_slice(v_new),
                h.narrow(0, chunk_begin, sequence_chunks).unsqueeze(0)
                 .contiguous(),
                dense_slice(d_o), scale,
                raw_g=dense_slice(raw_g), A_log=A_log, dt_bias=dt_bias,
                initial_state=None, dht=None, cu_seqlens=None,
                chunk_indices=None, chunk_size=chunk_size, safe_gate=safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                disable_recompute=True, use_exp2=True, state_v_first=False))
            chunk_begin += sequence_chunks

        # Token gradients are concatenated along the token axis; the scalar
        # gradients (dA, dbias) are summed, because each sequence contributed
        # an independent reduction.
        restored = []
        for output_index in range(8):
            values = [result[output_index] for result in sequence_results]
            if values[0] is None:
                restored.append(None)
            elif output_index < 5:
                restored.append(torch.cat(
                    [value.squeeze(0) for value in values], dim=1).contiguous())
            else:
                total = values[0]
                for value in values[1:]:
                    total = total + value
                restored.append(total)
        return tuple(restored)

    # A single packed sequence with a short tail is padded inside its last
    # chunk: zero-gradient rows change neither the math nor the chunk layout,
    # and the token gradients are sliced back afterwards.
    original_seqlen = seqlen
    original_heads = heads
    padded_tail = seqlen % chunk_size != 0 and (cu is None or len(cu) == 2)
    token_dim = 1 if is_varlen else 2
    if padded_tail:
        padded_seqlen = ((seqlen + chunk_size - 1) // chunk_size) * chunk_size
        pad_rows = padded_seqlen - seqlen

        def pad_rows_of(tensor, repeat_last=False):
            if tensor is None:
                return None
            pad_shape = list(tensor.shape)
            pad_shape[token_dim] = pad_rows
            if repeat_last:
                tail = tensor.narrow(token_dim, seqlen - 1, 1) \
                    .expand(*pad_shape).clone()
            else:
                tail = tensor.new_zeros(pad_shape)
            return torch.cat((tensor, tail), dim=token_dim).contiguous()

        q, k, v = (pad_rows_of(tensor) for tensor in (q, k, v))
        beta = pad_rows_of(beta)
        # `gk` is cumulative: repeating its last value keeps every padded
        # contraction finite while contributing no gradient.
        gk = pad_rows_of(gk, repeat_last=True)
        Aqk, Akk = (pad_rows_of(tensor) for tensor in (Aqk, Akk))
        w, qg, kg, v_new, d_o = (pad_rows_of(tensor)
                                 for tensor in (w, qg, kg, v_new, d_o))
        raw_g = pad_rows_of(raw_g)
        seqlen = padded_seqlen
        cu = None if cu is None else (0, padded_seqlen)
        # Dense calls have no sequence metadata, including after tail padding.
        indices = None if cu is None else _canonical_chunk_indices(cu, chunk_size)

    # A2's fused Intra pipeline processes heads in pairs; a lone final head can
    # keep a stale correction from the previous launch.
    padded_head = bool(heads % 2 != 0 and is_a2_device)
    if padded_head:
        head_dim = 0 if is_varlen else 1

        def duplicate_head(tensor, dim):
            if tensor is None:
                return None
            return torch.cat(
                (tensor, tensor.narrow(dim, heads - 1, 1).clone()),
                dim=dim).contiguous()

        (q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, d_o, raw_g) = (
            duplicate_head(tensor, head_dim)
            for tensor in (q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, d_o,
                           raw_g))
        h = duplicate_head(h, 1 if is_varlen else 2)
        A_log = duplicate_head(A_log, 0)
        dt_bias = duplicate_head(dt_bias, 0)
        heads += 1

    result = launch(q, k, v, beta, gk, Aqk, Akk, w, qg, kg, v_new, h, d_o,
                    raw_g, A_log, dt_bias, scale, chunk_size, safe_gate,
                    lower_bound, use_gate_in_kernel,
                    cu_seqlens=cu, chunk_indices=indices)
    restored = []
    for index, value in enumerate(result):
        if value is None:
            restored.append(None)
            continue
        if padded_tail and index < 5:
            value = value.narrow(token_dim, 0, original_seqlen)
        if padded_head:
            if index < 5:
                value = value.narrow(0 if is_varlen else 1, 0, original_heads)
            elif index in (6, 7):
                value = value.narrow(0, 0, original_heads)
        restored.append(value.contiguous()
                        if padded_tail or padded_head else value)
    return tuple(restored)


def npu_merge_fwd_bwd_kernel(
        h, ag_hm, pre_or_post_num_ranks, rank, *, forward=True,
        state_v_first=False):
    """CP merge: h <- He_0, then h <- M_i @ h + He_i.

    Argument order matches FLA: ``h``, ``ag_hm``, ``pre_or_post_num_ranks``,
    ``rank``. ``h`` is written in place. ``state_v_first=False`` stores each
    head as [K, V]; ``True`` stores [V, K]. Both are [HV, 128, 128].
    """

    if not h.is_contiguous():
        raise RuntimeError(
            "npu_merge_fwd_bwd_kernel: h is written in place and must be contiguous."
        )
    loaded_torch_npu = sys.modules.get("torch_npu")
    if loaded_torch_npu is not None:
        # Public CANN formats: NCHW=0, ND=2, NCDHW=30, NCL=47.
        public_formats = {0, 2, 30, 47}
        for name, tensor in (("h", h), ("ag_hm", ag_hm)):
            try:
                actual_format = int(loaded_torch_npu.get_npu_format(tensor))
            except Exception as exc:
                raise RuntimeError(
                    f"npu_merge_fwd_bwd_kernel: cannot determine the real NPU format of {name}."
                ) from exc
            if actual_format not in public_formats:
                raise RuntimeError(
                    f"npu_merge_fwd_bwd_kernel: {name} must use a non-private format, "
                    f"got {actual_format}."
                )
    return _op("npu_merge_fwd_bwd_kernel")(
        h, ag_hm, int(pre_or_post_num_ranks), int(rank), bool(forward),
        bool(state_v_first), _current_stream_ptr(),
    )


# ---------------------------------------------------------------------------
# Which wrappers apply the in-place contract themselves
# ---------------------------------------------------------------------------
# These four are the ones a decode step calls with a state argument.  Each
# refuses a grad-requiring state and bumps the version counter inside its own
# frame, which is what __init__._get_direct_op reads this marker for: adding its
# generic mutation wrapper on top would bump the counter twice for one call, so
# exactly one side declares the contract for a given backend.
for _contract_op in (
        "npu_causal_conv1d_fn",
        "npu_causal_conv1d_update",
        "npu_recurrent_gated_delta_rule",
        "npu_recurrent_kda"):
    globals()[_contract_op]._fla_npu_inplace_contract = True
del _contract_op

# [stable-abi adapter] npu_pre_process_fwd_kernel_merged
def npu_pre_process_fwd_kernel_merged(k, w, u, g=None, *, gk=None, bg=None,
                                      v=None, cu_seqlens=None,
                                      chunk_size=64):
    """CP 前处理：把 token 窗口压成仿射链 (h | m)。

    与 aclnn 头文件逐参对齐（stream 固定在最后）：
    k/w/u 必给；g 与 gk 二选一；cu_seqlens 必给（varlen 打包窗口，
    也允许子区间 0 <= cu[0] < cu[-1] <= T）。返回 hm[Nseq, HV, K, V+K] FP32。

    bg 与 v 是 DPLR 专用参数，本版本不支持 DPLR：必须传 None，
    传非空直接抛 NotImplementedError（与 host 校验判据一致）。
    """

    if cu_seqlens is None:
        raise ValueError(
            "pre_process_fwd_kernel_merged requires cu_seqlens (varlen only): "
            "pass a host int list such as [bos, eos] or [0, s1, s2, ..., T]."
        )
    if (g is None) == (gk is None):
        raise ValueError("exactly one of g / gk must be provided.")
    if bg is not None:
        # TilingKey 3（USE_BG）不支持：传进来会静默按 GDN/KDA 语义算，宁可明确拒绝。
        raise NotImplementedError(
            "bg is not supported: DPLR is not implemented in this release (GDN/KDA only)."
        )
    if v is not None:
        raise NotImplementedError(
            "v is not supported: it is DPLR-only; GDN/KDA takes the values from u."
        )
    if chunk_size not in (None, 64):
        raise ValueError(
            f"pre_process_fwd_kernel_merged only supports chunk_size=64, got {chunk_size}."
        )

    return _op("npu_pre_process_fwd_kernel_merged")(
        k, w, u, g, gk, bg, v,
        _host_ints(cu_seqlens),
        64 if chunk_size is None else int(chunk_size),
        _current_stream_ptr(),
    )
