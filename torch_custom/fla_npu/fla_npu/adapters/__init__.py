"""Compatibility adapters for third-party model/operator packages."""

from .fla_kda import (
    FlaNpuChunkKDAFunction,
    get_fla_kda_call_counts,
    install_fla_kda_adapter,
    is_fla_kda_adapter_installed,
    remove_fla_kda_adapter,
    reset_fla_kda_call_counts,
)
from .recurrent_kda import (
    fused_recurrent_kda,
    fused_recurrent_kda_fwd,
    install_fla_recurrent_kda_adapter,
    is_fla_recurrent_kda_adapter_installed,
    remove_fla_recurrent_kda_adapter,
)
from .triton_ascend_kda import (
    install_triton_ascend_kda_adapter,
    is_triton_ascend_kda_adapter_installed,
    remove_triton_ascend_kda_adapter,
    triton_ascend_chunk_kda_fwd,
)

__all__ = [
    "FlaNpuChunkKDAFunction",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "get_fla_kda_call_counts",
    "install_fla_kda_adapter",
    "install_fla_recurrent_kda_adapter",
    "install_triton_ascend_kda_adapter",
    "is_fla_kda_adapter_installed",
    "is_fla_recurrent_kda_adapter_installed",
    "is_triton_ascend_kda_adapter_installed",
    "remove_fla_kda_adapter",
    "remove_fla_recurrent_kda_adapter",
    "remove_triton_ascend_kda_adapter",
    "reset_fla_kda_call_counts",
    "triton_ascend_chunk_kda_fwd",
]
