# SPDX-License-Identifier: BSD-3-Clause
"""Video delta-network linear attention on Ascend NPUs."""

from .frontend import vdn_forward_from_features

__all__ = ["vdn_forward_from_features"]
