# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# -----------------------------------------------------------------------------------------------------------

"""Standalone AscendC single-kernel FlashGDN backward (chunk_size=32, Dk=Dv=128).

Public interface aligns with ``attention/flash_gdn_grad`` while dispatching
exclusively to our pure AscendC ``aclnnFlashGdnGrad`` engine on Ascend 950.
"""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import torch

__all__ = [
    "FlashGDNMetadata",
    "flash_gdn_grad_metadata",
    "flash_gdn_grad",
]

_CHUNK_SIZE = 32
_HEAD_DIM = 128
_ACL_FORMAT_ND = 2

_DTYPE_TO_ACL = None
_RUNTIME_CACHE = None


def _get_dtype_to_acl():
    global _DTYPE_TO_ACL
    if _DTYPE_TO_ACL is None:
        import torch

        _DTYPE_TO_ACL = {
            torch.float32: 0,
            torch.float16: 1,
            torch.int8: 2,
            torch.int32: 3,
            torch.uint8: 4,
            torch.int16: 6,
            torch.int64: 9,
            torch.float64: 11,
            torch.bool: 12,
            torch.bfloat16: 27,
        }
    return _DTYPE_TO_ACL


@dataclass(frozen=True)
class FlashGDNMetadata:
    """Reusable packed sequence schedule for ``flash_gdn_grad``."""

    layout: str
    storage: tuple
    lengths: tuple
    starts: tuple
    groups: tuple


def _assemble_metadata(layout: str, storage: tuple, lengths: tuple, starts: tuple) -> FlashGDNMetadata:
    groups: dict[int, list[int]] = {}
    for index, length in enumerate(lengths):
        groups.setdefault(int(length), []).append(index)
    return FlashGDNMetadata(
        layout=layout,
        storage=storage,
        lengths=tuple(int(v) for v in lengths),
        starts=tuple(int(v) for v in starts),
        groups=tuple((int(length), tuple(ids)) for length, ids in groups.items()),
    )


def flash_gdn_grad_metadata(
    q: torch.Tensor,
    *,
    layout: str = "TND",
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
) -> FlashGDNMetadata:
    """Build a reusable host schedule matching ``flash_gdn_grad`` packed cache order."""
    import torch

    if layout not in ("BSND", "BNSD", "TND"):
        raise ValueError(f"unsupported layout {layout!r}; expected 'BSND', 'BNSD', or 'TND'")

    sequence = cu_seqlens if layout == "TND" else seqused
    if sequence is not None:
        if not isinstance(sequence, torch.Tensor) or sequence.ndim != 1 or sequence.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("cu_seqlens / seqused must be a 1-D int32 or int64 tensor")

    if layout == "TND":
        if q.ndim != 3 or seqused is not None or sequence is None or sequence.numel() < 2:
            raise ValueError("TND requires 3-D q [T, H, D] and cu_seqlens with at least two offsets")
        tokens = int(q.size(0))
        values = [int(v) for v in sequence.detach().cpu().tolist()]
        if values[0] != 0 or values[-1] != tokens:
            raise ValueError(f"cu_seqlens must start at 0 and end at T={tokens}, got [{values[0]}, ..., {values[-1]}]")
        lengths = tuple(b - a for a, b in pairwise(values))
        if any(length < 0 for length in lengths):
            raise ValueError("cu_seqlens must be non-decreasing")
        return _assemble_metadata(layout, (tokens,), lengths, tuple(values[:-1]))

    if q.ndim != 4 or cu_seqlens is not None:
        raise ValueError(f"{layout} requires 4-D q and optional seqused (not cu_seqlens)")
    batch = int(q.size(0))
    tokens = int(q.size(1 if layout == "BSND" else 2))
    if batch < 1:
        raise ValueError("batch size must be positive")
    if sequence is None:
        return _assemble_metadata(layout, (batch, tokens), (tokens,) * batch, (0,) * batch)
    if sequence.numel() != batch:
        raise ValueError(f"seqused length ({sequence.numel()}) must equal batch ({batch})")
    values = [int(v) for v in sequence.detach().cpu().tolist()]
    if any(v < 0 or v > tokens for v in values):
        raise ValueError(f"seqused values must lie in [0, {tokens}]")
    return _assemble_metadata(layout, (batch, tokens), tuple(values), (0,) * batch)


def _resolve_metadata(
    q: torch.Tensor,
    layout: str,
    metadata: Optional[FlashGDNMetadata],
    cu_seqlens: Optional[torch.Tensor],
    seqused: Optional[torch.Tensor],
) -> FlashGDNMetadata:
    if metadata is None or cu_seqlens is not None or seqused is not None:
        actual = flash_gdn_grad_metadata(q, layout=layout, cu_seqlens=cu_seqlens, seqused=seqused)
        if metadata is not None and metadata != actual:
            raise ValueError("explicit cu_seqlens/seqused do not match provided metadata")
        return actual
    if not isinstance(metadata, FlashGDNMetadata) or metadata.layout != layout:
        raise ValueError("metadata must be a FlashGDNMetadata matching layout")
    if layout == "TND":
        valid = (
            q.ndim == 3
            and metadata.storage == (int(q.size(0)),)
            and bool(metadata.starts)
            and metadata.starts[0] == 0
            and tuple(b - a for a, b in pairwise((*metadata.starts, int(q.size(0))))) == metadata.lengths
            and all(v >= 0 for v in metadata.lengths)
        )
    else:
        batch = int(q.size(0))
        tokens = int(q.size(1 if layout == "BSND" else 2))
        valid = (
            q.ndim == 4
            and metadata.storage == (batch, tokens)
            and len(metadata.lengths) == batch
            and metadata.starts == (0,) * batch
            and all(0 <= v <= tokens for v in metadata.lengths)
        )
    if not valid or metadata != _assemble_metadata(layout, metadata.storage, metadata.lengths, metadata.starts):
        raise ValueError("metadata shape or schedule does not match q")
    return metadata


def _build_seq_meta(meta: FlashGDNMetadata, hv: int) -> tuple[Optional[list[int]], int]:
    """Return (seq_meta_int64_list_or_None, total_packed_cache_rows)."""
    nseq = len(meta.lengths)
    group_info: dict[int, tuple[int, int, int]] = {}
    offset = 0
    for length, ids in meta.groups:
        chunks = 0 if length == 0 else (length + _CHUNK_SIZE - 1) // _CHUNK_SIZE
        group_rows = len(ids) * hv
        for pos, seq_id in enumerate(ids):
            group_info[seq_id] = (offset, group_rows, pos)
        offset += group_rows * chunks

    # Fast path: fixed-length BSND/BNSD without seqused matches kernel's hasSeqMeta == 0 formula exactly!
    if meta.layout in ("BSND", "BNSD"):
        tokens = meta.storage[1]
        if all(v == tokens for v in meta.lengths):
            return None, offset

    seq_meta: list[int] = []
    for seq_id in range(nseq):
        batch_idx = 0 if meta.layout == "TND" else seq_id
        start = meta.starts[seq_id]
        length = meta.lengths[seq_id]
        base_row, group_rows, local_pos = group_info[seq_id]
        seq_meta.extend([batch_idx, start, length, base_row, group_rows, local_pos])
    return seq_meta, offset


class _AclnnFlashGdnGradRuntime:
    def __init__(self) -> None:
        try:
            import fla_npu

            fla_npu.load_ascendc_opapi_libraries()
        except Exception:
            pass

        self._libs: list[ctypes.CDLL] = []
        self._load_candidate_libs()

        self.aclCreateTensor = self._resolve("aclCreateTensor")
        self.aclCreateTensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        self.aclCreateTensor.restype = ctypes.c_void_p

        self.aclDestroyTensor = self._resolve("aclDestroyTensor")
        self.aclDestroyTensor.argtypes = [ctypes.c_void_p]
        self.aclDestroyTensor.restype = ctypes.c_int32

        self.aclCreateIntArray = self._resolve("aclCreateIntArray")
        self.aclCreateIntArray.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64]
        self.aclCreateIntArray.restype = ctypes.c_void_p

        self.aclDestroyIntArray = self._resolve("aclDestroyIntArray")
        self.aclDestroyIntArray.argtypes = [ctypes.c_void_p]
        self.aclDestroyIntArray.restype = ctypes.c_int32

        self.get_ws = self._resolve("aclnnFlashGdnGradGetWorkspaceSize")
        self.get_ws.argtypes = [
            # 20 tensor inputs + 1 seqMeta intArray
            ctypes.c_void_p,  # q
            ctypes.c_void_p,  # k
            ctypes.c_void_p,  # v
            ctypes.c_void_p,  # g
            ctypes.c_void_p,  # beta
            ctypes.c_void_p,  # dO
            ctypes.c_void_p,  # dht
            ctypes.c_void_p,  # akk
            ctypes.c_void_p,  # aqkOptional
            ctypes.c_void_p,  # initialStateOptional
            ctypes.c_void_p,  # chunkStatesOptional
            ctypes.c_void_p,  # vNewOptional
            ctypes.c_void_p,  # qgOptional
            ctypes.c_void_p,  # kgOptional
            ctypes.c_void_p,  # gCumsumOptional
            ctypes.c_void_p,  # qRstdOptional
            ctypes.c_void_p,  # kRstdOptional
            ctypes.c_void_p,  # betaSigmoidOptional
            ctypes.c_void_p,  # aLogOptional
            ctypes.c_void_p,  # dtBiasOptional
            ctypes.c_void_p,  # seqMetaOptional (aclIntArray*)
            # 7 attrs
            ctypes.c_double,  # scale
            ctypes.c_bool,    # useQkL2normInKernel
            ctypes.c_bool,    # useGateInKernel
            ctypes.c_bool,    # useBetaSigmoidInKernel
            ctypes.c_bool,    # allowNegEigval
            ctypes.c_bool,    # disableRecompute
            ctypes.c_char_p,  # layout
            # 8 tensor outputs
            ctypes.c_void_p,  # dqOut
            ctypes.c_void_p,  # dkOut
            ctypes.c_void_p,  # dvOut
            ctypes.c_void_p,  # dh0Out
            ctypes.c_void_p,  # dgOut
            ctypes.c_void_p,  # dbetaOut
            ctypes.c_void_p,  # dALogOutOptional
            ctypes.c_void_p,  # dDtBiasOutOptional
            # workspaceSize, executor
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.get_ws.restype = ctypes.c_int32

        self.launch = self._resolve("aclnnFlashGdnGrad")
        self.launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.launch.restype = ctypes.c_int32

    def _load_candidate_libs(self) -> None:
        self._libs.append(ctypes.CDLL(None))
        candidates: list[str] = []
        custom_opp = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
        for entry in custom_opp.split(":"):
            if not entry:
                continue
            p = Path(entry)
            for rel in (
                "op_api/lib/libcust_opapi.so",
                "vendors/customize/op_api/lib/libcust_opapi.so",
                "libcust_opapi.so",
            ):
                cand = p / rel
                if cand.is_file():
                    candidates.append(str(cand))
        candidates.extend(["libcust_opapi.so", "libopapi.so"])
        for path in candidates:
            try:
                self._libs.append(ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL))
            except OSError:
                continue

    def _resolve(self, name: str):
        for lib in self._libs:
            fn = getattr(lib, name, None)
            if fn is not None:
                return fn
        raise RuntimeError(
            f"Unable to resolve ACLNN symbol {name!r}. "
            "Ensure libcust_opapi.so containing aclnnFlashGdnGrad is built and on ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH."
        )

    def make_tensor(self, t: Optional[torch.Tensor]) -> Optional[int]:
        if t is None:
            return None
        acl_dt = _get_dtype_to_acl().get(t.dtype)
        if acl_dt is None:
            raise ValueError(f"Unsupported tensor dtype for aclnnFlashGdnGrad: {t.dtype}")
        ndim = t.ndim
        if ndim == 0:
            view_dims = (ctypes.c_int64 * 1)(1)
            strides = (ctypes.c_int64 * 1)(1)
            dim_cnt = 1
        else:
            view_dims = (ctypes.c_int64 * ndim)(*t.shape)
            strides = (ctypes.c_int64 * ndim)(*t.stride())
            dim_cnt = ndim
        storage = t.untyped_storage()
        storage_numel = storage.nbytes() // t.element_size()
        storage_dims = (ctypes.c_int64 * 1)(storage_numel)
        data_ptr = storage.data_ptr() if storage.nbytes() > 0 else t.data_ptr()
        handle = self.aclCreateTensor(
            view_dims,
            dim_cnt,
            acl_dt,
            strides,
            int(t.storage_offset()),
            _ACL_FORMAT_ND,
            storage_dims,
            1,
            ctypes.c_void_p(data_ptr),
        )
        if not handle:
            raise RuntimeError("aclCreateTensor returned NULL")
        return handle

    def make_int_array(self, values: Optional[list[int]]) -> Optional[int]:
        if values is None:
            return None
        arr = (ctypes.c_int64 * len(values))(*values)
        handle = self.aclCreateIntArray(arr, len(values))
        if not handle:
            raise RuntimeError("aclCreateIntArray returned NULL")
        return handle


def _get_runtime() -> _AclnnFlashGdnGradRuntime:
    global _RUNTIME_CACHE
    if _RUNTIME_CACHE is None:
        _RUNTIME_CACHE = _AclnnFlashGdnGradRuntime()
    return _RUNTIME_CACHE


def flash_gdn_grad(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    Aqk: Optional[torch.Tensor] = None,
    Akk: Optional[torch.Tensor] = None,
    metadata: Optional[FlashGDNMetadata] = None,
    *,
    initial_state: Optional[torch.Tensor] = None,
    chunk_states: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    qg: Optional[torch.Tensor] = None,
    kg: Optional[torch.Tensor] = None,
    g_cumsum: Optional[torch.Tensor] = None,
    q_rstd: Optional[torch.Tensor] = None,
    k_rstd: Optional[torch.Tensor] = None,
    beta_sigmoid: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    strategy: str = "staged",
    layout: str = "TND",
):
    """Single-kernel AscendC FlashGDN backward (chunk_size=32, Dk=Dv=128).

    Returns ``(dq, dk, dv, dh0, dg, dbeta, dA_log, ddt_bias)``.
    """
    import torch

    del w, u  # Reserved in forward-cache ABI; not read by backward.

    if layout not in ("BSND", "BNSD", "TND"):
        raise ValueError(f"unsupported FlashGDN layout {layout!r}; expected 'BSND', 'BNSD', or 'TND'")
    if strategy not in ("staged", "persistent"):
        raise ValueError(f"unsupported FlashGDN strategy {strategy!r}; expected 'staged' or 'persistent'")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True")
    if use_gate_in_kernel and A_log is None:
        raise ValueError("use_gate_in_kernel=True requires A_log")
    if dt_bias is not None and A_log is None:
        raise ValueError("dt_bias requires A_log")

    if Akk is None:
        raise ValueError("Akk is required for flash_gdn_grad")
    if Akk.ndim != 3 or Akk.size(1) != _CHUNK_SIZE or Akk.size(2) != _CHUNK_SIZE:
        raise ValueError(
            f"flash_gdn_grad exclusively supports chunk_size=32 with Akk shape [R, 32, 32]; "
            f"got Akk shape {tuple(Akk.shape)}. chunk_size=64 is not supported by flash_gdn_grad."
        )
    if Aqk is not None and (Aqk.ndim != 3 or Aqk.size(1) != _CHUNK_SIZE or Aqk.size(2) != _CHUNK_SIZE):
        raise ValueError(
            f"flash_gdn_grad exclusively supports chunk_size=32 with Aqk shape [R, 32, 32]; "
            f"got Aqk shape {tuple(Aqk.shape)}."
        )

    meta = _resolve_metadata(q, layout, metadata, cu_seqlens, seqused)
    if q.shape != k.shape or v.ndim != q.ndim or do.shape != v.shape:
        raise ValueError("q/k must match in shape, and do must match v")

    head_axis = 2 if layout == "BSND" else 1
    hk = int(q.size(head_axis))
    hv = int(v.size(head_axis))
    dk = int(q.size(-1))
    dv = int(v.size(-1))
    if dk != _HEAD_DIM or dv != _HEAD_DIM:
        raise ValueError(
            f"flash_gdn_grad exclusively supports Dk=Dv=128; got Dk={dk}, Dv={dv}."
        )
    if hk < 1 or hv < 1 or hv % hk != 0 or (hv // hk) > 16:
        raise ValueError(f"HV ({hv}) must be a multiple of HK ({hk}) with G=HV/HK in [1, 16]")
    if g.shape != v.shape[:-1] or beta.shape != g.shape:
        raise ValueError(f"g {tuple(g.shape)} and beta {tuple(beta.shape)} must match v.shape[:-1] {tuple(v.shape[:-1])}")

    state_shape = (len(meta.lengths), hv, dk, dv)
    if dht.shape != state_shape:
        raise ValueError(f"dht shape {tuple(dht.shape)} must match {state_shape}")
    if initial_state is not None and initial_state.shape != state_shape:
        raise ValueError(f"initial_state shape {tuple(initial_state.shape)} must match {state_shape}")
    if A_log is not None and A_log.shape != (hv,):
        raise ValueError(f"A_log shape {tuple(A_log.shape)} must be ({hv},)")
    if dt_bias is not None and dt_bias.shape != (hv,):
        raise ValueError(f"dt_bias shape {tuple(dt_bias.shape)} must be ({hv},)")

    for name, tensor in (("q", q), ("k", k), ("v", v), ("do", do)):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be torch.bfloat16, got {tensor.dtype}")
    for name, tensor in (("g", g), ("beta", beta)):
        if tensor.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name} must be torch.bfloat16 or torch.float32, got {tensor.dtype}")
    for name, tensor in (("dht", dht), ("initial_state", initial_state), ("A_log", A_log), ("dt_bias", dt_bias)):
        if tensor is not None and tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be torch.float32, got {tensor.dtype}")
    if Akk.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Akk must be torch.float32 or torch.bfloat16, got {Akk.dtype}")

    scale_val = (dk ** -0.5) if scale is None else float(scale)
    if not math.isfinite(scale_val):
        raise ValueError("scale must be finite")

    seq_meta_list, expected_rows = _build_seq_meta(meta, hv)
    if expected_rows != int(Akk.size(0)):
        raise ValueError(
            f"Akk row count ({Akk.size(0)}) does not match packed schedule rows ({expected_rows})"
        )

    if disable_recompute:
        req_cache = {
            "chunk_states": chunk_states,
            "v_new": v_new,
            "qg": qg,
            "kg": kg,
            "g_cumsum": g_cumsum,
            "beta_sigmoid": beta_sigmoid,
        }
        if use_qk_l2norm_in_kernel:
            req_cache["q_rstd"] = q_rstd
            req_cache["k_rstd"] = k_rstd
        missing = [name for name, val in req_cache.items() if val is None]
        if missing:
            raise ValueError(f"disable_recompute=True requires cached tensors: {missing}")
        for name, val in req_cache.items():
            if int(val.size(0)) != expected_rows:
                raise ValueError(f"cached tensor {name} row count ({val.size(0)}) != {expected_rows}")
            if val.dtype != torch.float32:
                raise ValueError(f"cached tensor {name} must be torch.float32, got {val.dtype}")

    device = q.device
    if device.type != "npu":
        raise ValueError(f"flash_gdn_grad requires NPU tensors, got {device}")

    dq = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    dk_out = torch.empty(k.shape, dtype=torch.bfloat16, device=device)
    dv_out = torch.empty(v.shape, dtype=torch.bfloat16, device=device)
    dh0 = torch.empty(state_shape, dtype=torch.float32, device=device)
    dg = torch.empty(g.shape, dtype=g.dtype, device=device)
    dbeta = torch.empty(beta.shape, dtype=beta.dtype, device=device)
    dA_log = torch.empty((hv,), dtype=torch.float32, device=device) if (use_gate_in_kernel and A_log is not None) else None
    ddt_bias = (
        torch.empty((hv,), dtype=torch.float32, device=device)
        if (use_gate_in_kernel and dt_bias is not None)
        else None
    )

    rt = _get_runtime()
    acl_tensors: list[int] = []
    seq_meta_arr: Optional[int] = None

    def _wrap(t: Optional[torch.Tensor]) -> Optional[int]:
        h = rt.make_tensor(t)
        if h is not None:
            acl_tensors.append(h)
        return h

    try:
        with torch.npu.device(device):
            stream = torch.npu.current_stream(device)
            stream_ptr = int(stream.npu_stream)
            seq_meta_arr = rt.make_int_array(seq_meta_list)

            ws_size = ctypes.c_uint64(0)
            executor = ctypes.c_void_p(0)
            status = rt.get_ws(
                _wrap(q),
                _wrap(k),
                _wrap(v),
                _wrap(g),
                _wrap(beta),
                _wrap(do),
                _wrap(dht),
                _wrap(Akk),
                _wrap(Aqk),
                _wrap(initial_state),
                _wrap(chunk_states),
                _wrap(v_new),
                _wrap(qg),
                _wrap(kg),
                _wrap(g_cumsum),
                _wrap(q_rstd),
                _wrap(k_rstd),
                _wrap(beta_sigmoid),
                _wrap(A_log),
                _wrap(dt_bias),
                seq_meta_arr,
                ctypes.c_double(scale_val),
                ctypes.c_bool(bool(use_qk_l2norm_in_kernel)),
                ctypes.c_bool(bool(use_gate_in_kernel)),
                ctypes.c_bool(bool(use_beta_sigmoid_in_kernel)),
                ctypes.c_bool(bool(allow_neg_eigval)),
                ctypes.c_bool(bool(disable_recompute)),
                layout.encode("utf-8"),
                _wrap(dq),
                _wrap(dk_out),
                _wrap(dv_out),
                _wrap(dh0),
                _wrap(dg),
                _wrap(dbeta),
                _wrap(dA_log),
                _wrap(ddt_bias),
                ctypes.byref(ws_size),
                ctypes.byref(executor),
            )
            if status != 0:
                raise RuntimeError(f"aclnnFlashGdnGradGetWorkspaceSize failed with status={status}")

            ws_tensor = (
                torch.empty((int(ws_size.value),), dtype=torch.uint8, device=device)
                if ws_size.value > 0
                else None
            )
            if ws_tensor is not None:
                ws_tensor.record_stream(stream)
            ws_ptr = ctypes.c_void_p(ws_tensor.data_ptr() if ws_tensor is not None else 0)
            status = rt.launch(ws_ptr, ws_size, executor, ctypes.c_void_p(stream_ptr))
            if status != 0:
                raise RuntimeError(f"aclnnFlashGdnGrad failed with status={status}")
    finally:
        for h in acl_tensors:
            rt.aclDestroyTensor(h)
        if seq_meta_arr is not None:
            rt.aclDestroyIntArray(seq_meta_arr)

    return dq, dk_out, dv_out, dh0, dg, dbeta, dA_log, ddt_bias
