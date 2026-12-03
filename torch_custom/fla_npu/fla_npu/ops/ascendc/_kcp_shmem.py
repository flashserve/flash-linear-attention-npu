"""Collective bootstrap and lifetime of the native SHMEM backend."""
import torch
import torch.distributed as dist

from . import _stable


def _reports(group, value):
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
    def __init__(self, handle, stream, device, group, devices, *, exchange_mode, host):
        self.handle = handle
        self.stream = stream
        self.device = device
        self.group = group
        self.devices = devices
        self.reverse_ready = False
        self.reserve_reverse = False
        self.exchange_mode = exchange_mode
        self.host = host
        self.launch = None

    def gather_forward(self, q, k, v, gate, beta, alpha, bias, save_final, batch, *,
                       scale, lower_bound, layout, save_training, disable_recompute):
        if self.handle is None or torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("KCP SHMEM requires an open session on its creation stream")
        tensors = (q, k, v, gate, beta, alpha, bias, batch.local_cu_seqlens)
        for tensor in tensors:
            if tensor is not None:
                tensor.record_stream(self.stream)
        with torch.npu.device(self.device):
            if self.launch is None:
                self.launch = _stable._op("_kcp_fwd")
            return self.launch(
                self.handle, int(self.stream.npu_stream), *tensors,
                batch.pre_num_ranks_by_part, batch.post_num_ranks_by_part,
                batch.partition_layout, batch.front_num_seqs, batch.exchange_mode,
                layout, scale, lower_bound, save_final, save_training, disable_recompute,
                batch.metadata.num_chunks if disable_recompute else 0,
            )

    def _launch_reverse(self, batch, tensors, *, full_inputs=(), scale=0.0, lower_bound=-5.0):
        if not self.reverse_ready:
            _collective(self.group, self.devices, "bind reverse window",
                        lambda: self.host.prepare_reverse(self.handle))
            self.reverse_ready = True
        inputs = (*tensors, batch.local_cu_seqlens)
        for tensor in (*inputs, *full_inputs):
            if tensor is not None:
                tensor.record_stream(self.stream)
        return _stable._op("_kcp_bwd")(
            *inputs, self.handle, int(self.stream.npu_stream), batch.metadata.pre_num_ranks,
            batch.metadata.post_num_ranks, batch.exchange_mode != 0, scale, lower_bound, *full_inputs,
        )

    def check_completion(self):
        if self.handle is None:
            raise RuntimeError("KCP SHMEM plan is closed")
        with torch.npu.device(self.device):
            self._flush()
            status = self.host.drain(self.handle)
            if status:
                raise RuntimeError(f"KCP SHMEM forward or reverse did not complete (status {status})")

    def _flush(self):
        # Stable launches can still be on the torch_npu host queue. An ACL
        # stream wait can otherwise return before the queued work is submitted.
        # A session with no launches can be closed before Stable is loaded.
        flush = _stable._barrier_stream_fn() if self.launch is not None or self.reverse_ready else None
        if flush is None:
            self.stream.synchronize()
        else:
            flush(self.device.index)

    def _close_named(self):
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
            raise RuntimeError("KCP SHMEM forward or reverse did not complete on " + "; ".join(failed))

    def close(self):
        if self.handle is None:
            return
        with torch.npu.device(self.device):
            self._close_named()


def open_shmem_session(device, rank, group, devices, *, heads, transport, rank_to_pe,
                       exchange_mode, reserve_reverse):
    """Exchange the UID on the control group and let the native library own the session."""
    from ._kcp_shmem_host import Config, host_library, peer_array

    with torch.inference_mode(False), torch.npu.device(device):
        def prepare():
            host = host_library()
            stream = torch.npu.current_stream(device)
            config = Config(device.index, rank, len(rank_to_pe), heads, transport, exchange_mode,
                            reserve_reverse, int(stream.npu_stream))
            peers = peer_array(rank_to_pe)
            host.preflight(config, peers)
            return host, stream, config, peers

        host, stream, config, peers = _collective(group, devices, "preflight", prepare)
        root = rank_to_pe.index(0)
        uid = _collective(group, devices, "bootstrap ID",
                          lambda: host.uid() if rank == root else None)
        broadcast = [uid]
        dist.broadcast_object_list(broadcast, src=dist.get_global_rank(group, root), group=group)
        handle = _collective(
            group, devices, "create session (restart group on failure)",
            lambda: host.create(config, peers, broadcast[0]),
        )
        state = _ShmemState(handle, stream, device, group, devices, exchange_mode=exchange_mode, host=host)
        state.reserve_reverse = reserve_reverse
        return state
