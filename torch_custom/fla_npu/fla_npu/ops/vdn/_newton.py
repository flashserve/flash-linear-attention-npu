"""The FP32 Newton–Schulz inverse for VDN systems with a token-count spectral bound."""

import math

import torch

SPECTRAL_BOUND = 405.0
TARGET_RESIDUAL = 1e-7


def schedule(bound):
    scale = 2.0 / (2.0 + bound)
    steps = math.ceil(math.log2(math.log(TARGET_RESIDUAL) / math.log1p(-scale)))
    return scale, steps


def video_schedule(tokens):
    if tokens <= SPECTRAL_BOUND:
        return _SCALE, ITERATIONS
    # BF16 normalization rounds both the norm and the final key. The squared
    # norm can exceed one; leave room for both roundings and Gram accumulation.
    return schedule(tokens * (1.0 + 1.0 / 32))


_SCALE, ITERATIONS = schedule(SPECTRAL_BOUND)


def _split_operand(value, axis):
    maximum = value.abs().amax(dim=axis, keepdim=True).clamp_min(1e-30)
    # Exact power of two per row of M or column of X. Each high part has
    # at most 8 significant integer bits in these units, so a length-128
    # high-high dot is exact with FP32 accumulation (128 * 256**2 < 2**24).
    exponent = maximum.contiguous().view(torch.int32) & 0x7f800000
    unit = (exponent - (7 << 23)).view(torch.float32)
    high = torch.round(value / unit) * unit
    return high, value - high


def inverse_correction(matrix, estimate, eye):
    """Compute X(I-MX) without losing the small residual in an FP32 GEMM."""
    mh, ml = _split_operand(matrix, -1)
    xh, xl = _split_operand(estimate, -2)
    residual = eye - torch.bmm(mh, xh)
    residual.sub_(torch.bmm(mh, xl))
    residual.sub_(torch.bmm(ml, estimate))
    return torch.bmm(estimate, residual)


def refine_inverse_(system, estimate, eye, *, negated):
    for first in range(0, estimate.size(0), 8):
        matrix = system[first:first + 8]
        x = estimate[first:first + 8]
        x.add_(inverse_correction(-matrix if negated else matrix, x, eye))


def inverse(system, eye, scale=_SCALE, steps=ITERATIONS):
    # X1 = c I (2 I - M c I). Both initial products reduce to elementwise work.
    x = torch.add(eye * (2.0 * scale), system, alpha=-(scale * scale))
    two_eye = eye * 2.0
    for _ in range(1, steps):
        correction = torch.bmm(system, x)
        correction.neg_().add_(two_eye)
        x = torch.bmm(x, correction)
        del correction
    return x


def inverse_sub(system, eye, scale=_SCALE, steps=ITERATIONS):
    """Use one broadcast subtraction to form each FP32 Newton correction."""
    x = torch.add(eye * (2.0 * scale), system, alpha=-(scale * scale))
    two_eye = eye * 2.0
    for _ in range(1, steps):
        correction = torch.bmm(system, x)
        torch.sub(two_eye, correction, out=correction)
        x = torch.bmm(x, correction)
    return x
