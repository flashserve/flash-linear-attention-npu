"""GLM ordinary PD Verify after the model's input-projection communication."""

import math

from . import _stable


def npu_glm_kda_pd_verify(
    qkv,
    g1,
    beta,
    g2,
    conv_taps,
    conv_history,
    a_log,
    dt_bias,
    norm_weight,
    checkpoint,
    query_start_loc,
    state_indices,
    conv_num_accepted,
    correction,
    key_gate,
    decay_cache,
    normalized_key_cache,
    *,
    lower_bound=-5.0,
    norm_eps=1e-6,
):
    """Return gated [C,64,128] on the request owner and update history and request-row records."""
    import torch

    if qkv.ndim != 2 or qkv.shape[1] != 24576:
        raise ValueError("expected post-projection qkv [C,24576]")
    c = qkv.size(0)
    if state_indices.ndim != 1 or correction.ndim != 4 or checkpoint.ndim != 4:
        raise ValueError("expected page IDs [B], records [R,N,S,D] and checkpoint [P,N,V,K]")
    b, r, p = state_indices.numel(), correction.size(0), checkpoint.size(0)
    bf, fp, i32 = torch.bfloat16, torch.float32, torch.int32

    def check(x, shape, dtype, contiguous=True):
        if x.shape != shape or x.dtype != dtype or x.device != qkv.device:
            raise ValueError(f"expected {shape} {dtype} on {qkv.device}")
        if contiguous and not x.is_contiguous():
            raise ValueError(f"expected a contiguous {shape} tensor")

    check(qkv, (c, 24576), bf)
    check(g1, (1, c, 64, 128), bf)
    check(beta, (1, c, 64), bf)
    check(g2, (c, 64, 128), bf)
    check(conv_taps, (4, 24576), bf)
    check(conv_history, (p, 8, 24576), bf, False)
    check(checkpoint, (p, 64, 128, 128), bf, False)
    check(a_log, (64,), fp)
    check(dt_bias, (8192,), fp)
    if norm_weight.dtype not in (bf, fp):
        raise ValueError("norm_weight requires BF16 or FP32")
    check(norm_weight, (128,), norm_weight.dtype)
    check(query_start_loc, (b + 1,), i32)
    check(state_indices, (b,), i32, False)
    check(conv_num_accepted, (b,), i32)
    check(correction, (r, 64, 6, 128), fp)
    check(key_gate, (r, 64, 6, 256), bf)
    check(decay_cache, correction.shape, bf)
    check(normalized_key_cache, correction.shape, bf)
    if p < 1 or r < b or not -5 <= lower_bound < 0 or not math.isfinite(norm_eps) or norm_eps <= 0:
        raise ValueError("invalid page/record capacity or gate/normalization attributes")
    hp, hr, hc = conv_history.stride()
    sp, sh, sv, sk = checkpoint.stride()
    if (
        hc != 1
        or hr < 24576
        or hp < 7 * hr + 24576
        or (sv, sk) != (128, 1)
        or sh < 16384
        or sp < 63 * sh + 16384
        or any(x % 16 for x in (hp, hr, sp, sh))
    ):
        raise ValueError("expected non-overlapping, aligned SD history and [V,K] checkpoint pages")
    if not c or not b:
        return torch.zeros_like(g2)
    # Represent the physical page span as a contiguous view. ACLNN must not materialize
    # a dense copy of a padded state pool, especially for the mutable convolution history.
    history = conv_history.as_strided(((p - 1) * hp + 7 * hr + 24576,), (1,))
    state = checkpoint.as_strided(((p - 1) * sp + 63 * sh + 16384,), (1,))
    return _stable._op("glm_kda_pd_verify")(
        qkv,
        g1.squeeze(0),
        beta.squeeze(0),
        g2,
        conv_taps,
        history,
        a_log,
        dt_bias,
        norm_weight.float(),
        state,
        query_start_loc,
        state_indices.contiguous(),
        conv_num_accepted,
        correction,
        key_gate,
        decay_cache,
        normalized_key_cache,
        p,
        hp,
        hr,
        sp,
        sh,
        lower_bound,
        norm_eps,
        _stable._current_stream_ptr(),
    )
