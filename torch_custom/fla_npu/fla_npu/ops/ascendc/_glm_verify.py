"""Ordinary GLM RecoverSSM Verify on Arch22. Metadata and records stay on device."""
import functools
import threading

from . import _stable

_thread_streams = threading.local()


@functools.lru_cache(maxsize=16)
def _projection_backend(device):
    """Only enable the grouped GEMM on the runtime with verified BF16 projections."""
    import torch
    try:
        import torch_npu
        from torch_npu.npu.utils import get_cann_version
        if (torch.__version__.split("+")[0] == "2.7.1" and torch_npu.__version__ == "2.7.1.post5"
                and get_cann_version() == "9.2.0" and torch.npu.get_device_name(device) == "Ascend910B3"):
            return torch_npu
    except (AttributeError, ImportError, RuntimeError):
        pass
    return None


def _grouped_projection(backend, x, weight):
    return backend.npu_grouped_matmul([x], [weight.T], group_type=-1, split_item=0)[0]


def _gate_stream(device):
    import torch
    streams = getattr(_thread_streams, "by_device", None)
    if streams is None:
        streams = _thread_streams.by_device = {}
    if device not in streams:
        if torch.npu.is_current_stream_capturing():
            return None
        streams[device] = torch.npu.Stream(device=device)
    return streams[device]


@functools.lru_cache(maxsize=1)
def _fused_core_available():
    """Filtered wheels can package the original Verify core without its fused companion."""
    import ctypes
    import os
    context = _stable._layer_context()
    libraries = (context["libraries"] if context else
                 (os.getenv("FLA_NPU_OP_API_LIBS") or os.getenv("FLA_NPU_OP_API_LIB", "")).split(os.pathsep))
    return any(hasattr(ctypes.CDLL(path), "aclnnGlmKdaVerifyFusedGetWorkspaceSize")
               for path in libraries if path)


def _unit(x):
    import torch
    x = x.float()
    squared = x.square().sum(-1, keepdim=True)
    return x * torch.where(squared > 0, squared, 1.).rsqrt()


def _convolve(qkv, weight, history, starts, pages, accepted, *, clear_output=True, source_pages=None,
              max_query_len=-1, conv_taps=None):
    import torch
    from . import causal_conv1d_update
    sd = history.transpose(1, 2)
    # Only the alternate (channel-major) layout needs packing. Keep slot 0 as
    # the native convolution's null slot, even with multiple padding requests.
    pack = sd.stride(2) != 1
    ids = pages
    if pack:
        source = pages if source_pages is None else source_pages
        active = (source >= 0) & (source < history.size(0)) & (starts[1:] > starts[:-1])
        safe = torch.where(active, source, 0).long()
        selected = sd.index_select(0, safe).contiguous()
        sd = torch.cat((torch.zeros_like(selected[:1]), selected), dim=0)
        row = torch.arange(1, pages.numel() + 1, device=pages.device, dtype=pages.dtype)
        ids = torch.where(active, row, 0)
    allocate = torch.zeros_like if clear_output else torch.empty_like
    output = allocate(qkv, memory_format=torch.contiguous_format)
    if conv_taps is None:
        conv_taps = weight[:, 0].T.to(qkv.dtype).contiguous()
    causal_conv1d_update(qkv, sd, conv_taps,
                         activation="silu", conv_state_indices=ids,
                         num_accepted_tokens=accepted, query_start_loc=starts,
                         null_block_id=0, max_query_len=max_query_len, out=output)
    if pack:
        # DS packing uses a request-local null slot. The model permits physical
        # page zero for convolution in this layout. Route all aliases of an
        # inactive request to the same writeback value as the live owner.
        zero_owner = torch.where(safe == 0, ids, 0).amax()
        rows = torch.where(safe == 0, zero_owner, ids)
        update = torch.where(rows[:,None,None] > 0, sd.index_select(0,rows.long()), selected)
        history.index_copy_(0,safe,update.transpose(1,2))
    return output


def npu_glm_kda_recover_ssm(hidden, in_weight, decay_b, gate_b, conv_weight, a_log, dt_bias,
                            norm_weight, out_weight, conv_state, checkpoint, correction, key_gate,
                            query_start_loc, state_indices, *, conv_num_accepted=None, record_rows=None,
                            pending=None, lower_bound, norm_eps, out=None, decay_cache=None,
                            normalized_key_cache=None, store_raw_gate=True, conv_taps=None):
    """Verify one rank-local layer. Optional BF16 conv_taps contain conv_weight[:, 0].T after rounding."""
    import torch
    from torch.nn.functional import linear, softplus
    if pending is not None:
        raise ValueError("Arch22 ordinary Verify expects pending=None")
    if normalized_key_cache is not None and decay_cache is None:
        raise ValueError("normalized_key_cache requires decay_cache")
    if checkpoint.ndim != 4 or checkpoint.shape[2:] != (128, 128) or hidden.ndim != 2:
        raise ValueError("expected checkpoint [M,N,128,128] and hidden [T,H]")
    tokens, h = hidden.shape
    slots, heads, d, _ = checkpoint.shape
    p = heads * d
    batch = state_indices.numel()
    if correction.ndim != 4:
        raise ValueError("expected correction [R,N,Q,128]")
    r, _, capacity, _ = correction.shape
    bf, fp, i32 = torch.bfloat16, torch.float32, torch.int32
    def check(tensor, shape, dtypes):
        if tuple(tensor.shape) != tuple(shape) or tensor.dtype not in dtypes or tensor.device != hidden.device:
            raise ValueError(f"expected {shape}, {dtypes} on {hidden.device}, got {tensor.shape}, {tensor.dtype}, {tensor.device}")
    check(hidden, (tokens, h), (bf,))
    check(in_weight, (3*p+heads+2*d, h), (bf,))
    for weight in (decay_b, gate_b):
        check(weight, (p, d), (bf,))
    check(out_weight, (h, p), (bf,))
    check(conv_weight, (3*p, 1, 4), (fp,))
    if conv_taps is not None:
        check(conv_taps, (4, 3*p), (bf,))
        conv_taps = conv_taps.contiguous()
    check(a_log, (heads,), (fp,))
    check(dt_bias, (p,), (fp,))
    check(norm_weight, (d,), (fp, bf))
    check(checkpoint, (slots, heads, d, d), (fp, bf))
    check(correction, (r, heads, capacity, d), (fp,))
    check(key_gate, (r, heads, capacity, 2*d), (bf,))
    for cache in (decay_cache, normalized_key_cache):
        if cache is not None:
            check(cache, correction.shape, (bf,))
    check(state_indices, (batch,), (i32,))
    check(query_start_loc, (batch+1,), (i32,))
    if conv_state.ndim != 3 or conv_state.size(2) < capacity + 2 or not capacity or not slots:
        raise ValueError("expected a convolution history covering the verification window")
    check(conv_state, (slots, 3*p, conv_state.size(2)), (bf,))
    if record_rows is not None:
        check(record_rows, (batch,), (i32,))
    elif batch > r:
        raise ValueError("insufficient per-request record rows")
    if conv_num_accepted is not None:
        check(conv_num_accepted, (batch,), (i32,))
    if out is None:
        out = torch.empty_like(hidden)
    check(out, hidden.shape, (bf,))
    if not tokens or not batch:
        return out.zero_()

    starts = query_start_loc.contiguous()
    pages = state_indices.contiguous()
    if conv_num_accepted is None:
        conv_num_accepted = torch.ones_like(pages)
    fused = (lower_bound is not None and record_rows is None and not store_raw_gate and
            decay_cache is not None and normalized_key_cache is not None and
            all(t.is_contiguous() for t in (checkpoint, correction, key_gate, decay_cache, normalized_key_cache))
            and _fused_core_available())
    short_window = fused and capacity == 6 and conv_state.size(2) == 8 and heads == 64 and batch <= 50
    # These partial M tiles matched the ordinary BF16 input projection bit-for-bit in
    # direct tests on the pinned runtime. Aligned and smaller M can round differently.
    backend = None
    grouped_input = 32 < tokens < 128 and tokens % 16 != 0
    # In the next two M tiles only change the output, preserving the model's input bits.
    grouped_output = grouped_input or (128 <= tokens < 160 and tokens % 16 != 0)
    if (short_window and h == 4096 and checkpoint.dtype == bf and grouped_output
            and not torch.is_grad_enabled() and out.is_contiguous() and not torch._C._is_alias_of(out, out_weight)
            and all(t.is_contiguous() for t in (hidden, in_weight, out_weight))):
        candidate = _projection_backend(hidden.device)
        if (candidate is not None and hasattr(candidate, "npu_grouped_matmul")
                and all(candidate.get_npu_format(t) in (0, 2) for t in (hidden, in_weight, out_weight))):
            backend = candidate
    if backend is not None and grouped_input:
        merged = _grouped_projection(backend, hidden, in_weight)
    else:
        merged = linear(hidden, in_weight)
    qkv, raw_beta, f_a, g_a = merged.split([3*p, heads, d, d], dim=-1)
    if not fused:
        pages = torch.where((pages > 0) & (pages < slots), pages, 0)
    overlap = short_window and batch >= 4 and checkpoint.dtype == bf and not torch.is_grad_enabled()
    side = _gate_stream(hidden.device) if overlap else None
    if side is not None:
        main = torch.npu.current_stream(hidden.device)
        side.wait_stream(main)
        with torch.npu.stream(side):
            raw_g = linear(f_a, decay_b).view(tokens, heads, d)
            gate = linear(g_a, gate_b).view(tokens, heads, d)
        for source in (merged, decay_b, gate_b):
            source.record_stream(side)
    else:
        raw_g = linear(f_a, decay_b).view(tokens, heads, d)
        gate = linear(g_a, gate_b).view(tokens, heads, d)
    # Convolution consumes QKV and can run concurrently with the two gate GEMMs.
    convolved = _convolve(qkv, conv_weight, conv_state, starts, pages, conv_num_accepted.contiguous(),
                          clear_output=not fused, source_pages=state_indices,
                          max_query_len=6 if short_window else -1, conv_taps=conv_taps).view(tokens, 3, heads, d)
    if side is not None:
        main.wait_stream(side)
        raw_g.record_stream(main)
        gate.record_stream(main)
    if fused:
        gated = _stable._op("glm_kda_verify_fused")(
            convolved, raw_g, gate, merged, a_log.contiguous(), dt_bias.contiguous(),
            norm_weight.float().contiguous(), checkpoint, starts, pages, correction, key_gate, decay_cache,
            normalized_key_cache, lower_bound, norm_eps, _stable._current_stream_ptr())
        if backend is not None:
            out.copy_(_grouped_projection(backend, gated.view(tokens, p), out_weight))
        elif not torch.is_grad_enabled() and out.is_contiguous() and not torch._C._is_alias_of(out, out_weight):
            torch.mm(gated.view(tokens, p), out_weight.T, out=out)
        else:
            out.copy_(linear(gated.view(tokens, p), out_weight))
        return out
    q, raw_k, v = convolved.unbind(1)
    k = _unit(raw_k)
    q = _unit(q) * (d**-0.5)
    gate_input = raw_g.float() + dt_bias.view(heads, d)
    a = a_log.exp().view(heads, 1)
    log_decay = -a * softplus(gate_input) if lower_bound is None else lower_bound * (a * gate_input).sigmoid()
    decay = log_decay.exp()
    u, y = _stable._op("mega_kda_verify_core")(q.contiguous(), k.contiguous(), decay.contiguous(),
        raw_beta.float().sigmoid().contiguous(), v.contiguous(), checkpoint.contiguous(), starts, pages,
        _stable._current_stream_ptr())

    # Gather the short token windows on device. Inactive positions retain the caller's data.
    position = starts[:-1, None] + torch.arange(capacity, device=hidden.device, dtype=i32)
    live = ((position < starts[1:, None]) & (position < tokens) & (pages[:, None] > 0))[:, None, :, None]
    select = position.clamp(0, tokens-1).long().reshape(-1)
    rows = None
    if record_rows is not None:
        rows = torch.where((record_rows >= 0) & (record_rows < r), record_rows, r).long()
    def save(dst, src):
        # Explicit mappings may contain several invalid rows. Route them to a
        # private last row so that skipping a request cannot overwrite row 0.
        storage = dst if rows is None else torch.cat((dst, dst.new_zeros((1, *dst.shape[1:]))))
        current = dst[:batch] if rows is None else storage.index_select(0, rows)
        new = src.index_select(0, select).view(batch, capacity, heads, d).transpose(1, 2)
        result = torch.where(live, new.to(dst.dtype), current)
        if rows is None:
            current.copy_(result)
        else:
            storage.index_copy_(0, rows, result)
            dst.copy_(storage[:r])
    save(correction, u)
    save(key_gate[..., :d], raw_k)
    if store_raw_gate or decay_cache is None:
        save(key_gate[..., d:], raw_g)
    if decay_cache is not None:
        save(decay_cache, decay)
    if normalized_key_cache is not None:
        save(normalized_key_cache, k)
    y = y.float()
    norm = y * (y.square().mean(-1, keepdim=True) + norm_eps).rsqrt()
    gated = (norm * norm_weight.float() * gate.float().sigmoid()).to(bf).reshape(tokens, p)
    valid = torch.arange(tokens, device=hidden.device, dtype=i32) < starts[-1:]
    out.copy_(torch.where(valid[:, None], linear(gated, out_weight), 0))
    return out
