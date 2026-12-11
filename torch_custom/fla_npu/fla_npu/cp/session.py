"""SHMEM Host C ABI and collective lifetime of a KDA CP session."""

import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
from weakref import WeakKeyDictionary

KCP_FORWARD_MODES = {
    "all_gather_em": 1,
    "ptp_scan_em": 2,
    "ptp_direct_em": 3,
    "all_gather_pruned_em": 4,
}
RELAY_LAYOUTS = {"ptp_state_relay_wave": 3, "ptp_state_relay_head": 4,
                "ptp_packed_relay_head": 5, "ptp_packed_relay_tail_first": 6,
                "ptp_packed_relay_wave": 10}
MAX_I32 = (1 << 31) - 1
MAX_I64 = (1 << 63) - 1


class Config(C.Structure):
    _fields_ = [
        ("device", C.c_int32),
        ("rank", C.c_uint32),
        ("world", C.c_uint32),
        ("heads", C.c_uint32),
        ("transport", C.c_uint32),
        ("exchange_mode", C.c_uint32),
        ("stream", C.c_size_t),
    ]


class HostLibrary:
    def __init__(self, path):
        self._library = C.CDLL(str(path))
        byte_ptr = C.POINTER(C.c_uint8)
        words_ptr = C.POINTER(C.c_int64)
        config_ptr = C.POINTER(Config)
        self._version = self._bind("abi_version", C.c_uint32)
        if self._version() != 2:
            raise RuntimeError(f"incompatible KCP Host ABI in {path}")
        self._error = self._bind("last_error", C.c_char_p)
        self._supports_training_caches = self._bind("supports_training_caches", C.c_int, C.POINTER(C.c_int))
        self._uid_size = self._bind("uid_size", C.c_size_t)
        self._uid = self._bind("get_uid", C.c_int, byte_ptr, C.c_size_t)
        self._preflight = self._bind("preflight", C.c_int, config_ptr, words_ptr)
        self._create = self._bind("create", C.c_int, config_ptr, words_ptr, byte_ptr, C.c_size_t, words_ptr)
        self._seal = self._bind("seal", C.c_int, C.c_int64)
        self._drain = self._bind("drain", C.c_int, C.c_int64, C.POINTER(C.c_int))
        self._destroy = self._bind("destroy", C.c_int, C.c_int64)
        self._read_context = self._bind("read_context", C.c_int, C.c_int64, words_ptr, C.c_size_t)

    def _bind(self, name, result, *args):
        call = getattr(self._library, "kcp_host_" + name)
        call.restype = result
        call.argtypes = args
        return call

    def _check(self, status):
        if status:
            detail = self._error().decode("utf-8", "replace")
            raise RuntimeError(f"KCP Host: {detail or status}")

    def preflight(self, config, peers):
        self._check(self._preflight(C.byref(config), peers))

    def supports_training_caches(self):
        supported = C.c_int()
        self._check(self._supports_training_caches(C.byref(supported)))
        return bool(supported.value)

    def uid(self):
        data = (C.c_uint8 * self._uid_size())()
        self._check(self._uid(data, len(data)))
        return bytes(data)

    def create(self, config, peers, uid):
        if not isinstance(uid, bytes) or len(uid) != self._uid_size():
            raise ValueError("invalid KCP SHMEM UID")
        data = (C.c_uint8 * len(uid)).from_buffer_copy(uid)
        handle = C.c_int64()
        self._check(self._create(C.byref(config), peers, data, len(data), C.byref(handle)))
        return handle.value

    def seal(self, handle):
        self._check(self._seal(handle))

    def drain(self, handle):
        completion = C.c_int()
        self._check(self._drain(handle, C.byref(completion)))
        return completion.value

    def destroy(self, handle):
        self._check(self._destroy(handle))

    def read_context(self, handle, world):
        words = (C.c_int64 * (world + 5))()
        self._check(self._read_context(handle, words, len(words)))
        return tuple(words)


@lru_cache(maxsize=None)
def _load(path):
    return HostLibrary(path)


def host_library():
    from ..ops.ascendc import _stable

    # The C++ loader resolves the same directory via dladdr on the Stable library.
    return _load(Path(_stable._lib_path()).resolve().with_name("libkcp_shmem_forward_host.so"))


def peer_array(ranks):
    return (C.c_int64 * len(ranks))(*ranks)


_companion_groups = WeakKeyDictionary()
_forward_agreement_groups = WeakKeyDictionary()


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


def _forward_agreement_group(control_group):
    import torch.distributed as dist

    members = sorted(dist.get_process_group_ranks(control_group))
    if control_group not in _forward_agreement_groups:
        # Isolate tag zero from application traffic on the caller's group.
        _forward_agreement_groups[control_group] = dist.new_group(
            ranks=members, backend="gloo", use_local_synchronization=True,
        )
    local_rank = dist.get_rank()
    return _forward_agreement_groups[control_group], tuple(rank for rank in members if rank != local_rank)


def _check_kcp_forward_abi():
    from pathlib import Path
    from ..ops.ascendc import _stable
    from .._op_abi import elf_exported_symbols

    context = _stable._layer_context()
    paths = (context["libraries"] if context else
             (os.environ.get("FLA_NPU_OP_API_LIBS") or os.environ.get("FLA_NPU_OP_API_LIB", "")).split(os.pathsep))
    marker = "flaKcpForwardPreprocessedInputsAbi"
    required = ("aclnnFlashKdaCpFwdGetWorkspaceSize", "aclnnFlashKdaCpFwd", marker)
    libraries = {}
    for path in paths:
        if path:
            exports = elf_exported_symbols(Path(path), prefixes=(b"aclnn", marker.encode("ascii")))
            for symbol in required:
                if symbol in exports:
                    libraries.setdefault(symbol, path)
    missing = set(required) - libraries.keys()
    if missing:
        raise RuntimeError("install a matching KCP forward OPP. Missing: " + ", ".join(sorted(missing)))
    if len(set(libraries.values())) != 1:
        raise RuntimeError("KCP forward requires its workspace query, launch and ABI marker in the same OPP")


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


def _require_eager(npu):
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    if is_capturing is not None and is_capturing():
        raise NotImplementedError("flash_kda_cp does not support NPU graph capture")


def _reports(group, value):
    import torch.distributed as dist

    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, value, group=group)
    return reports


def _collective(group, devices, phase, operation):
    value = None
    try:
        value = operation()
        error = None
    except Exception as exc:
        error = str(exc)
    try:
        errors = _reports(group, error)
    except RuntimeError as exc:
        message = f"KCP SHMEM {phase} failed while exchanging rank status"
        if error is not None:
            message += f". Local operation failed with {error}"
        raise RuntimeError(message) from exc
    failed = [f"rank {rank} device {devices[rank]}: {reason}"
              for rank, reason in enumerate(errors) if reason is not None]
    if failed:
        raise RuntimeError(f"KCP SHMEM {phase} failed: " + "; ".join(failed))
    return value


class _ShmemState:
    def __init__(self, handle, stream, device, group, devices, *, exchange_mode, host, supports_training_caches,
                 forward_agreement=None):
        self.handle = handle
        self.stream = stream
        self.device = device
        self.group = group
        self.devices = devices
        self.exchange_mode = exchange_mode
        self.host = host
        self.supports_training_caches = supports_training_caches
        self.forward_agreement = forward_agreement
        self.relay_layout = 0
        self.launch = None

    def forward(self, q, k, v, gate, beta, alpha, bias, save_final, batch, *,
                       scale, lower_bound, layout, save_training, disable_recompute, state_v_first,
                       return_intermediate_states, relay_enabled=False, safe_gate, use_gate_in_kernel, use_qk_l2norm_in_kernel,
                       use_beta_sigmoid_in_kernel):
        import torch

        from ..ops.ascendc import _stable

        if self.handle is None or torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("KCP SHMEM requires an open session on its creation stream")
        tensors = (q, k, v, gate, beta, alpha, bias, batch.local_cu_seqlens)
        for tensor in tensors:
            if tensor is not None:
                tensor.record_stream(self.stream)
        with torch.npu.device(self.device):
            if self.launch is None:
                self.launch = _stable._op("_kcp_fwd")
            single_world = (batch.partition_layout == 0 and (len(self.devices) == 4 or
                            (relay_enabled and len(self.devices) == 8))
                            and len(batch.metadata.global_cu_seqlens) == 2)
            protocol_layout = (self.relay_layout if relay_enabled else 2) if single_world else batch.partition_layout
            if relay_enabled and self.relay_layout >= 5 and not save_final and batch.partition_layout == 0:
                protocol_layout = self.relay_layout
            return self.launch(
                self.handle, int(self.stream.npu_stream), *tensors,
                batch.pre_num_ranks_by_part, batch.post_num_ranks_by_part,
                protocol_layout, batch.front_num_seqs, batch.exchange_mode,
                layout, scale, lower_bound, state_v_first, safe_gate, use_gate_in_kernel,
                use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, save_final, save_training, disable_recompute,
                batch.metadata.num_chunks if disable_recompute or return_intermediate_states else 0,
            )

    def check_completion(self):
        import torch

        if self.handle is None:
            raise RuntimeError("KCP SHMEM session is closed")
        with torch.npu.device(self.device):
            self._flush()
            status = self.host.drain(self.handle)
            if status:
                raise RuntimeError(f"KCP SHMEM forward did not complete (status {status})")

    def _flush(self):
        from ..ops.ascendc import _stable

        # Stable launches can still be on the torch_npu host queue. An ACL
        # stream wait can otherwise return before the queued work is submitted.
        # A session with no launches can be closed before Stable is loaded.
        flush = _stable._barrier_stream_fn() if self.launch is not None else None
        if flush is None:
            self.stream.synchronize()
        else:
            flush(self.device.index)

    def close(self):
        import torch

        if self.handle is None:
            return
        with torch.npu.device(self.device):
            handle = self.handle
            _collective(self.group, self.devices, "seal", lambda: self.host.seal(handle))
            _collective(self.group, self.devices, "flush submissions", self._flush)
            status = _collective(self.group, self.devices, "drain", lambda: self.host.drain(handle))
            self.handle = None
            _collective(self.group, self.devices, "finalize", lambda: self.host.destroy(handle))
            errors = _reports(self.group, status)
            failed = [f"rank {rank} device {self.devices[rank]}: status {code}"
                      for rank, code in enumerate(errors) if code]
            if failed:
                raise RuntimeError("KCP SHMEM forward did not complete on " + "; ".join(failed))


def open_shmem_session(device, rank, group, devices, *, heads, transport, rank_to_pe,
                       exchange_mode, forward_agreement=None):
    """Exchange the UID on the control group and let the native library own the session."""
    import torch
    import torch.distributed as dist

    with torch.inference_mode(False), torch.npu.device(device):
        def prepare():
            host = host_library()
            stream = torch.npu.current_stream(device)
            config = Config(device.index, rank, len(rank_to_pe), heads, transport, exchange_mode,
                            int(stream.npu_stream))
            peers = peer_array(rank_to_pe)
            host.preflight(config, peers)
            return host, stream, config, peers, host.supports_training_caches()

        host, stream, config, peers, supports_training_caches = _collective(group, devices, "preflight", prepare)
        root = rank_to_pe.index(0)
        uid = _collective(group, devices, "bootstrap ID",
                          lambda: host.uid() if rank == root else None)
        broadcast = [uid]
        dist.broadcast_object_list(broadcast, src=dist.get_global_rank(group, root), group=group)
        handle = _collective(
            group, devices, "create session (restart group on failure)",
            lambda: host.create(config, peers, broadcast[0]),
        )
        return _ShmemState(handle, stream, device, group, devices, exchange_mode=exchange_mode, host=host,
                           supports_training_caches=supports_training_caches, forward_agreement=forward_agreement)


class FlashKdaCpSession:
    """Own a SHMEM session across batches on the creation stream."""

    def __init__(self, shmem, rank, world_size, num_heads):
        self._shmem = shmem
        self.rank = rank
        self.world_size = world_size
        self.num_heads = num_heads
        self._batch_id = 0

    def check_completion(self):
        self._shmem.check_completion()

    def close(self):
        self._shmem.close()


def create_flash_kda_cp_session(*, cp_group, num_heads):
    """Create the configured SHMEM forward window once for the CP group."""
    import socket

    import torch
    import torch.distributed as dist

    if not dist.is_initialized() or cp_group is None or dist.get_rank(cp_group) < 0:
        raise ValueError("an initialized CP process group containing this process is required")
    group = _control_group(cp_group)
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    mode = os.environ.get("FLA_NPU_KCP_SHMEM_ENGINE", "mte")
    strategy = os.environ.get("FLA_NPU_KCP_EXCHANGE_MODE", "all_gather_pruned_em")
    relay_layout = RELAY_LAYOUTS.get(strategy, 0)
    exchange_mode = KCP_FORWARD_MODES.get("ptp_scan_em" if relay_layout else strategy)
    transport = {"mte": 1, "rdma": 2, "mte-roce": 3}.get(mode)
    error = None
    fast_agreement = False
    try:
        if transport is None:
            raise ValueError("FLA_NPU_KCP_SHMEM_ENGINE must be mte, rdma or mte-roce")
        if (relay_layout == 10 and world != 4) or (relay_layout >= 5 and world != 6 and not (relay_layout in (6, 10) and world == 4)):
            raise ValueError("packed relay requires CP6 or the CP4 tail-first protocol")
        if exchange_mode is None:
            raise ValueError("FLA_NPU_KCP_EXCHANGE_MODE must select a supported SHMEM forward mode")
        _require_eager(torch.npu)
        if world < 2 or type(num_heads) is not int or not 1 <= num_heads <= 128:
            raise ValueError("KCP SHMEM context needs multiple ranks and 1–128 value heads")
        device = torch.device("npu", torch.npu.current_device())
        _check_kcp_forward_abi()
        fast_agreement = (torch.npu.get_device_name(device).startswith("Ascend950") and
                          hasattr(dist, "P2POp") and hasattr(dist, "batch_isend_irecv"))
    except (TypeError, ValueError, RuntimeError) as exc:
        error = exc if isinstance(exc, NotImplementedError) else str(exc)
    signature = mode, num_heads, strategy
    # Negotiate on the existing group before peers can enter a different protocol.
    _agree(group, (*signature, 1) if fast_agreement else signature, error)

    placement = _reports(group, (socket.gethostname(), device.index))
    if len(set(placement)) != world or (transport == 1 and len({host for host, _ in placement}) != 1):
        raise ValueError("KCP SHMEM needs distinct devices and MTE requires a single host in this build")
    # Keep logical CP ordering independent of the physical PE placement.
    physical_order = {member: pe for pe, member in enumerate(sorted(placement))}
    rank_to_pe = tuple(physical_order[member] for member in placement)
    forward_agreement = _forward_agreement_group(group) if fast_agreement else None
    shmem = open_shmem_session(
        device, rank, group, tuple(placement), heads=num_heads, transport=transport,
        rank_to_pe=rank_to_pe, exchange_mode=exchange_mode, forward_agreement=forward_agreement,
    )
    shmem.relay_layout = relay_layout if mode == "mte" and fast_agreement else 0
    return FlashKdaCpSession(shmem, rank, world, num_heads)
