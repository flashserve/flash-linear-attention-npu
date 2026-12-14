# SPDX-License-Identifier: BSD-3-Clause
"""The FP32 Newton–Schulz inverse for VDN systems with a token-count spectral bound."""

import math

TARGET_RESIDUAL = 1e-7


def schedule(bound):
    scale = 2.0 / (2.0 + bound)
    steps = math.ceil(math.log2(math.log(TARGET_RESIDUAL) / math.log1p(-scale)))
    return scale, steps


def video_schedule(tokens):
    # Bound the norm changes from both BF16 roundings for every K.
    return schedule(tokens * (1.0 + 1.0 / 32))
