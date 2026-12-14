"""The FP32 Newton–Schulz inverse for VDN systems with a token-count spectral bound."""

import math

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
