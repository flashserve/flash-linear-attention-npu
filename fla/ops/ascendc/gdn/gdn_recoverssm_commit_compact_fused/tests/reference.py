"""vLLM 3694757f, recoverssm_gdn.py and recoverssm.py, after plan creation."""
import numpy as np


def bf16(x):
    """Round FP32 to BF16, returning raw 16-bit storage."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    return np.where(np.isnan(x), (bits >> 16) | 64, rounded).astype(np.uint16)


def unpack(x):
    if x.dtype == np.uint16:
        return (x.astype(np.uint32) << 16).view(np.float32)
    return x


def reference(pages, plan, null_block_id, align_mode, high=False):
    """Use original sources even when the boundary overwrites the source."""
    conv, state, correction, key, decay = pages
    key = np.repeat(key, state.shape[2] // key.shape[2], axis=2)
    windows = conv.copy()
    output = unpack(state).astype(np.float64 if high else np.float32)
    src, dst, lengths, boundary, recovery, boundary_lengths = plan
    history = conv.shape[-1] - correction.shape[-2] + 1
    for b, (s, f, n) in enumerate(zip(src, dst, lengths)):
        if min(s, f) <= null_block_id or n == 0:
            continue
        targets = [(f, n, n)]
        if align_mode and boundary[b] > null_block_id and boundary[b] != f:
            r = recovery[b]
            m = r if boundary_lengths is None else boundary_lengths[b]
            targets.append((boundary[b], m, r))
        for block, steps, offset in targets:
            h = unpack(state[:, s]).astype(output.dtype)
            for t in range(steps):
                d = unpack(decay[:, s, :, t])[..., None, None]
                c = correction[:, s, :, t, :, None].astype(np.float64)
                k = unpack(key[:, s, :, t, None, :])
                # Round the decay product first, then emulate the outer-product FMA.
                h = ((d * h) + c * k).astype(output.dtype)
            output[:, block] = h
            windows[:, block, :, :history] = conv[:, s, :, offset - 1:offset - 1 + history]
    if not high and state.dtype == np.uint16:
        output = unpack(bf16(output))
    return windows, output


def metrics(actual, golden, same_precision, is_bf16):
    """Precision 2.1 section 5, finite values. Check exceptional values first."""
    threshold, floor = (2.**-8, 2.**-16) if is_bf16 else (2.**-14, 2.**-30)
    good = np.isfinite(golden)
    for x in (actual, same_precision):
        if not np.array_equal(x[~good], golden[~good], equal_nan=True) or not np.isfinite(x[good]).all():
            raise AssertionError("non-finite mismatch")
    g = golden[good]
    small = np.abs(g) < threshold

    def measure(x):
        error = np.abs(g - x[good])
        relative = error[~small] / (np.abs(g[~small]) + 1e-7)
        return np.array([relative.max(initial=0), relative.mean() if relative.size else 0,
                         np.sqrt(np.mean(error**2)) if error.size else 0,
                         np.count_nonzero(small & (error > floor))])

    return measure(actual) / np.maximum(measure(same_precision), [floor, floor, floor, 1])
