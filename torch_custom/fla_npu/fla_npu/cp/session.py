# SPDX-License-Identifier: BSD-3-Clause
"""Session for the A3 standalone SHMEM transport."""
import ctypes as C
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


def estimate_flash_kda_cp_memory_bytes(*, world_size, num_heads, max_tokens_per_rank=None,
                                      local_world_size=None, exchange_mode=None, multiroot=None,
                                      max_cache_mb=None, enable_training=False, disable_recompute=False,
                                      return_intermediate_states=False, safe_gate=True, aic_cores=32,
                                      mix_reserve_bytes=16 << 20):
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
    if (enable_training or disable_recompute or return_intermediate_states or exchange_mode is not None
            or multiroot is not None or max_cache_mb is not None):
        raise NotImplementedError("A3 supports automatic inference scheduling only")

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
    steady = fixed + max(banks, default=0)
    growth = fixed + sum(banks)
    return dict(arch=2201, exchange_mode="auto", multiroot=mr, shmem_window_bytes=window,
                shmem_heap_bytes=heap, workspace_bytes_est=steady, workspace_growth_peak_bytes=growth,
                total_steady_bytes=heap + steady, total_growth_peak_bytes=heap + growth)


class FlashKdaCpSession:
    """One device, one stream and one process-local SHMEM window."""

    def __init__(self, group, rank, world, local, heads, capacity, strict, endpoint):
        import torch
        self.group = group
        self.rank, self.world_size, self.local_world_size = rank, world, local
        self.node_rank, self.local_rank = divmod(rank, local)
        self.num_heads, self.max_tokens_per_rank = heads, capacity
        self._framework_transpose = False
        self.enable_training = False
        self.strict_agree = strict
        self.device = torch.device("npu", torch.npu.current_device())
        self.stream = torch.npu.current_stream().npu_stream
        self._epoch = self._batch_id = 0
        self._bound = None
        self._lib = _native.library()
        ids = _native.I * world
        top = _native.Topology(world, rank, ids(*range(world)), ids(*(r // local for r in range(world))))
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

    def check_completion(self):
        self._check()
        _native.check(self._lib.FlashKdaCpCheck(), "FlashKdaCpCheck")

    def close(self):
        if self.stream is not None:
            self._check()
            self.stream = None
            _native.check(self._lib.FlashKdaCpClose(), "FlashKdaCpClose")
            self._bound = None


def create_flash_kda_cp_session(*, cp_group, num_heads, local_world_size=None,
                                max_tokens_per_rank=None, enable_training=False, control_group=None,
                                engine: str | None = None, exchange_mode: str | None = None,
                                max_cache_mb: int | None = None, multiroot: bool | None = None,
                                strict_agree: bool = False, mr_radix4: bool | None = None,
                                mr_2wave: bool = False, mr_force: bool = False,
                                mr_dual_chassis_bridge: bool = False, mr_stageb_prune: bool = True,
                                force_fast_scan: bool = False, _virtual_local_world_size: int | None = None):
    """Open an A3 session. Rank order must follow contiguous physical hosts."""
    import torch
    import torch.distributed as dist

    if not dist.is_initialized() or cp_group is None or dist.get_rank(cp_group) < 0:
        raise ValueError("an initialized CP group is required")
    _require_eager(torch.npu)
    rank, world = dist.get_rank(cp_group), dist.get_world_size(cp_group)
    group = cp_group if control_group is None else control_group
    if dist.get_process_group_ranks(group) != dist.get_process_group_ranks(cp_group):
        raise ValueError("control_group must have the same ordered ranks as cp_group")
    local = min(world, int(os.environ.get("LOCAL_WORLD_SIZE", 16))) if local_world_size is None else local_world_size
    if not 2 <= world <= 128 or type(local) is not int or not 1 <= local <= 16:
        raise ValueError("A3 requires 2..128 ranks and 1..16 ranks per host")
    if type(num_heads) is not int or not 1 <= num_heads <= 128:
        raise ValueError("invalid A3 value head capacity")
    if max_tokens_per_rank is not None and (type(max_tokens_per_rank) is not int or max_tokens_per_rank < 1):
        raise ValueError("invalid token capacity")
    if (enable_training or engine is not None or exchange_mode is not None or max_cache_mb is not None or
            multiroot is not None or mr_radix4 is not None or mr_2wave or mr_force or mr_dual_chassis_bridge or
            not mr_stageb_prune or force_fast_scan or _virtual_local_world_size is not None):
        raise NotImplementedError("A3 implements forward with automatic scheduling only")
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
    _agree(group, (world, local, num_heads, max_tokens_per_rank, strict_agree, endpoint))
    return FlashKdaCpSession(group, rank, world, local, num_heads, max_tokens_per_rank, strict_agree, endpoint)
