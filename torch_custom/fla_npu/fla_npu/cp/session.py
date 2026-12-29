# SPDX-License-Identifier: BSD-3-Clause
"""Session for the A3 standalone SHMEM transport."""
import ctypes as C
import hashlib
import math
from dataclasses import dataclass
import os
import socket

from . import _native


def _agree(group, signature, error=None):
    import torch
    import torch.distributed as dist

    reports = [None] * dist.get_world_size(group)
    with torch.inference_mode(False):
        dist.all_gather_object(reports, (signature, error), group=group)
    errors = [f"rank {i}: {failure}" for i, (_, failure) in enumerate(reports) if failure is not None]
    if any(value != reports[0][0] for value, _ in reports):
        errors.append("CP ranks disagree on plan metadata, forward options or build fingerprint")
    if errors:
        exception = NotImplementedError if any(isinstance(failure, NotImplementedError) for _, failure in reports) else ValueError
        raise exception("Flash KDA CP preflight failed: " + "; ".join(errors))


def _require_eager(npu):
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    if is_capturing is not None and is_capturing():
        raise NotImplementedError("flash_kda_cp does not support NPU graph capture")


_ARENA_BANKS, _HELPER_BANKS = 24, 8  # ABI storage capacities, not launch widths


@dataclass(frozen=True)
class FlashKdaCpSessionConfig:
    """A3 policy. Explicit cache budgets cover optional scan banks, in MiB."""
    exchange_mode: str | None = None
    multiroot: bool | None = None
    max_cache_mb: int | None = None
    engine: str | None = None


def _protocol(mode, roots, budget, world, local):
    if budget is not None and (type(budget) is not int or not 64 <= budget <= 8192):
        raise ValueError("max_cache_mb must be an integer in [64,8192]")
    if roots is not None and type(roots) is not bool:
        raise ValueError("multiroot must be bool or None")
    if mode is None or mode == "auto":
        return {None: 0, False: 2, True: 3}[roots]
    if mode == "intra_direct_relay":
        if roots or world > local:
            raise ValueError("intra_direct_relay requires one host without multiroot")
        return 1
    if mode == "ptp_scan_em" and not roots:
        return 2
    if mode == "hierarchical_scan" and roots is not False:
        return 3
    raise NotImplementedError("unsupported or inconsistent A3 protocol selection")


def estimate_flash_kda_cp_memory_bytes(*, world_size, num_heads, max_tokens_per_rank=None,
                                      local_world_size=None, exchange_mode=None, multiroot=None,
                                      max_cache_mb=None, enable_training=False, disable_recompute=False,
                                      return_intermediate_states=False, safe_gate=True, aic_cores=32,
                                      mix_reserve_bytes=16 << 20, qk_heads=None, num_segments=None,
                                      num_chunks=None, has_initial_state=False, output_final_state=False,
                                      partition_layout="contiguous", use_qk_l2norm_in_kernel=True,
                                      use_beta_sigmoid_in_kernel=True):
    """Estimate A3 session storage, excluding caller tensors and layout conversions.

    Mirror Symmetric, BindRegions and LayoutExtra in workspace.h. Both growth
    tiers can coexist when a session grows from a short to a long shard.
    """
    if (type(world_size) is not int or not 2 <= world_size <= 128 or
            type(num_heads) is not int or not 1 <= num_heads <= 128):
        raise ValueError("invalid A3 rank count or head capacity")
    local = min(world_size, 16) if local_world_size is None else local_world_size
    length = 32768 if max_tokens_per_rank is None else max_tokens_per_rank
    if type(local) is not int or not 1 <= local <= 16 or type(length) is not int or length < 1:
        raise ValueError("invalid local size or token capacity")
    from .kda import _cache_specs
    protocol = _protocol(exchange_mode, multiroot, max_cache_mb, world_size, local)
    if any(type(x) is not bool for x in (enable_training, disable_recompute, return_intermediate_states,
                                         has_initial_state, output_final_state, use_qk_l2norm_in_kernel,
                                         use_beta_sigmoid_in_kernel, safe_gate)):
        raise ValueError("expected bool memory options")
    if disable_recompute and not enable_training:
        raise ValueError("disable_recompute requires training")
    if protocol >= 2 and (enable_training or return_intermediate_states):
        raise ValueError("A3 checkpoints require auto or relay")
    if partition_layout not in ("contiguous", "zigzag") or (partition_layout == "zigzag" and length % 2):
        raise ValueError("invalid partition layout or length")
    h = num_heads if qk_heads is None else qk_heads
    segments = min(64, length) if num_segments is None else num_segments
    minimum = 2 if partition_layout == "zigzag" else 1
    if (type(h) is not int or not 1 <= h <= num_heads or num_heads % h or
            type(segments) is not int or not minimum <= segments <= min(64, length)):
        raise ValueError("invalid Q/K heads or local segment count")
    maximum = segments + (length-segments)//64
    chunks = maximum if num_chunks is None else num_chunks
    if type(chunks) is not int or not max(segments, (length+63)//64) <= chunks <= maximum:
        raise ValueError("invalid C64 chunk count")
    rows = segments if has_initial_state or minimum == 2 else 1
    specs = _cache_specs(length, h, num_heads, rows, chunks, enable_training, disable_recompute,
                         return_intermediate_states, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel)
    saved = sum(math.prod(shape)*size for shape, size in filter(None, specs))
    final = segments*num_heads*128*128*4 if output_final_state else 0
    output = length*num_heads*128*2

    def aligned(size, unit):
        return ((size + unit - 1) // unit) * unit

    # Reserved symmetric banks are invariant across streams and active widths.
    groups, helpers, line, state = _ARENA_BANKS, _HELPER_BANKS, 64, 128 * 128 * 4
    # FlashKdaCpOpen reserves C1 channels for one or two hosts.
    # A complete eight-rank stripe can participate even with a partial
    # final stripe. Reservation is independent of the per-shape plan.
    direct = world_size <= 2 * local
    mr = world_size >= 8
    lane = state // 2 + 2 * line
    lanes = 4 * (world_size - 2).bit_length() + 2 + 4 * direct + 22 * mr
    control = groups * (4096 + 5 * state) + 2 * state + helpers * 4096 + 8192
    window = control + groups * (aligned(lanes * lane, 512) + (4 + 4 * (world_size - 2).bit_length()) * lane)
    if world_size % 8 == 0:
        window += groups * (4096 + 5 * state + 22 * lane)
    heap = aligned(window, 2 << 20)
    prep = 4 * 0x26000 + 2048
    tile = 128 * 4 + 3 * 64 * 128 * 2 + 64 * 64 * 2
    per_group = 160 * tile + 2 * 64 * 128 * 2 + 128 * 128 * 2 + 64 * 128 * 4 + state * (1 + direct)
    fixed = (groups + helpers) * prep + groups * per_group
    banks = [aligned(groups * 16 * 8, 512) + groups * (cap - 160) * tile
             for cap in (256, 512) if length > (160 if cap == 256 else 256) * 64]
    if protocol or enable_training or return_intermediate_states or partition_layout == "zigzag":
        banks = []
    budget = sum(banks) if max_cache_mb is None else max_cache_mb << 20
    steady = fixed + max((v for v in banks if v <= budget), default=0)
    growth = fixed + sum(banks) if sum(banks) <= budget else steady
    return dict(arch=2201, exchange_mode=("auto", "intra_direct_relay", "ptp_scan_em", "hierarchical_scan")[protocol],
                multiroot=mr and protocol not in (1, 2), shmem_window_bytes=window,
                cache_bytes=saved, out_bytes=output, final_state_bytes=final,
                total_with_outputs_bytes=heap + growth + saved + output + final,
                shmem_heap_bytes=heap, workspace_bytes_est=steady, workspace_growth_peak_bytes=growth,
                total_steady_bytes=heap + steady, total_growth_peak_bytes=heap + growth)


def _group_topology(placements):
    """Preserve logical ranks. Group PEs by host and visible device ordinal."""
    hosts = {}
    keys = []
    for rank, (node, ordinal) in enumerate(placements):
        host = hosts.setdefault(node, len(hosts))
        keys.append((host, ordinal, rank))
    by_pe = sorted(keys)
    pes = [0] * len(keys)
    for pe, (_, _, rank) in enumerate(by_pe):
        pes[rank] = pe
    nodes = tuple(k[0] for k in by_pe)
    return tuple(pes), nodes, max(nodes.count(h) for h in hosts.values())


def _placement(group, world, device):
    import torch
    import torch.distributed as dist
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    ordinal = visible[device].strip() if device < len(visible) else ""
    # Keep host names local. Ordinal ties (e.g. isolated containers) use CP rank.
    node = hashlib.sha256(socket.gethostname().encode()).digest()
    placements = [None] * world
    with torch.inference_mode(False):
        dist.all_gather_object(placements, (node, int(ordinal) if ordinal.isdecimal() else device), group=group)
    return _group_topology(placements)


class FlashKdaCpSession:
    """One device, one stream and one process-local SHMEM window."""

    def __init__(self, group, rank, world, local, heads, capacity, strict, endpoint, topology=None):
        import torch
        self.group = group
        self.rank, self.world_size, self.local_world_size = rank, world, local
        if topology is None:
            topology = tuple(range(world)), tuple(r // local for r in range(world))
        self.rank_to_pe, self.host_by_pe = topology
        pe = self.rank_to_pe[rank]
        self.node_rank = self.host_by_pe[pe]
        self.local_rank = self.host_by_pe[:pe].count(self.node_rank)
        self.num_heads, self.max_tokens_per_rank = heads, capacity
        self._boundaries = None
        self.enable_training = False
        self.strict_agree = strict
        self.device = torch.device("npu", torch.npu.current_device())
        self.stream = torch.npu.current_stream().npu_stream
        self._epoch = self._batch_id = 0
        self._bound = None
        self._lib = _native.library()
        self.exchange_mode = "auto"
        self.max_cache_mb = None
        self._protocol = 0
        ids = _native.I * world
        top = _native.Topology(world, rank, ids(*self.rank_to_pe), ids(*self.host_by_pe))
        _native.check(self._lib.FlashKdaCpOpen(C.byref(top), endpoint.encode(), self.stream), "FlashKdaCpOpen")

    def _check(self):
        import torch
        _require_eager(torch.npu)
        if self.stream is None or torch.npu.current_stream().npu_stream != self.stream:
            raise RuntimeError("expected an open A3 session on the creation stream")

    @property
    def capacity_heads(self):
        return self.num_heads

    @property
    def current_epoch(self):
        return self._epoch

    @property
    def max_safe_epoch(self):
        return 0xffffff

    @property
    def epoch_headroom(self):
        return self.max_safe_epoch - self._epoch

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def check_completion(self):
        import torch
        self._check()
        torch.npu.current_stream().synchronize()
        _native.check(self._lib.FlashKdaCpCheck(), "FlashKdaCpCheck")

    def close(self):
        if self.stream is not None:
            self._check()
            self.stream = None
            _native.check(self._lib.FlashKdaCpClose(), "FlashKdaCpClose")
            self._bound = self._boundaries = None


def _build_identity():
    """Resolve the loaded object, even when the loader used a soname."""
    lib = _native.library()
    class Info(C.Structure):
        _fields_ = [("name", C.c_char_p), ("base", C.c_void_p),
                    ("symbol", C.c_char_p), ("address", C.c_void_p)]
    info = Info()
    if not C.CDLL(None).dladdr(C.cast(lib.FlashKdaCpOpen, C.c_void_p), C.byref(info)):
        raise RuntimeError("cannot resolve A3 library")
    digest = hashlib.sha256()
    with open(info.name, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return lib.FlashKdaCpCapabilities(), digest.hexdigest()


def create_flash_kda_cp_session(*, cp_group, num_heads, local_world_size=None,
                                max_tokens_per_rank=None, enable_training=False, control_group=None,
                                engine: str | None = None, exchange_mode: str | None = None,
                                max_cache_mb: int | None = None, multiroot: bool | None = None,
                                strict_agree: bool = False, mr_radix4: bool | None = None,
                                mr_2wave: bool = False, mr_force: bool = False,
                                mr_dual_chassis_bridge: bool = False, mr_stageb_prune: bool = True,
                                force_fast_scan: bool = False, _virtual_local_world_size: int | None = None,
                                config: FlashKdaCpSessionConfig | None = None):
    """Open an A3 session. Explicit local_world_size requests host-major rank order."""
    import torch
    import torch.distributed as dist

    if not dist.is_initialized() or cp_group is None or dist.get_rank(cp_group) < 0:
        raise ValueError("an initialized CP group is required")
    _require_eager(torch.npu)
    rank, world = dist.get_rank(cp_group), dist.get_world_size(cp_group)
    group = cp_group if control_group is None else control_group
    if dist.get_process_group_ranks(group) != dist.get_process_group_ranks(cp_group):
        raise ValueError("control_group must have the same ordered ranks as cp_group")
    _agree(group, (world, local_world_size is None))
    topology = None
    local = local_world_size
    if local is None:
        pes, nodes, local = _placement(group, world, torch.npu.current_device())
        topology = pes, nodes
    error = identity = protocol = None
    try:
        if not 2 <= world <= 128 or type(local) is not int or not 1 <= local <= 16:
            raise ValueError("A3 requires 2..128 ranks and 1..16 ranks per host")
        if type(num_heads) is not int or not 1 <= num_heads <= 128:
            raise ValueError("invalid A3 value head capacity")
        if max_tokens_per_rank is not None and (type(max_tokens_per_rank) is not int or max_tokens_per_rank < 1):
            raise ValueError("invalid token capacity")
        if config is not None:
            if not isinstance(config, FlashKdaCpSessionConfig):
                raise TypeError("expected FlashKdaCpSessionConfig")
            if any(x is not None for x in (engine, exchange_mode, multiroot, max_cache_mb)):
                raise ValueError("specify either config or individual options")
            engine, exchange_mode = config.engine, config.exchange_mode
            multiroot, max_cache_mb = config.multiroot, config.max_cache_mb
        if (engine not in (None, "auto", "shmem") or mr_radix4 is not None or mr_2wave or mr_force or
                mr_dual_chassis_bridge or not mr_stageb_prune or force_fast_scan or _virtual_local_world_size is not None):
            raise NotImplementedError("unsupported A3 transport or protocol option")
        if type(enable_training) is not bool or type(strict_agree) is not bool:
            raise ValueError("session flags must be bool")
        protocol = _protocol(exchange_mode, multiroot, max_cache_mb, world, local)
        identity = _build_identity()
    except (TypeError, ValueError, RuntimeError, OSError, AttributeError, NotImplementedError) as exc:
        error = exc
    _agree(group, (world, local, num_heads, max_tokens_per_rank, strict_agree, enable_training,
                   identity, protocol, max_cache_mb), error)
    endpoint = os.environ.get("BOOTSTRAP")
    if not endpoint:
        values = [None]
        if rank == 0:
            with socket.socket() as sock:
                sock.bind(("", 0))
                host = socket.gethostbyname(socket.gethostname())
                values[0] = f"tcp://{host}:{sock.getsockname()[1]}"
        dist.broadcast_object_list(values, src=dist.get_global_rank(group, 0), group=group)
        endpoint = values[0]
    _agree(group, (world, local, num_heads, max_tokens_per_rank, strict_agree, endpoint, enable_training))
    session = FlashKdaCpSession(group, rank, world, local, num_heads, max_tokens_per_rank, strict_agree, endpoint, topology)
    try:
        _native.check(session._lib.FlashKdaCpConfigure(protocol, max_cache_mb or 0), "FlashKdaCpConfigure")
    except Exception:
        session.close()
        raise
    session.enable_training = enable_training
    session._protocol = protocol
    session.exchange_mode = ("auto", "intra_direct_relay", "ptp_scan_em", "hierarchical_scan")[protocol]
    session.max_cache_mb = max_cache_mb
    return session
