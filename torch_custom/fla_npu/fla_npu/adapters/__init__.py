"""Compatibility adapters for third-party model/operator packages."""

from .recurrent_gdn import (
    fused_recurrent_gated_delta_rule,
    fused_recurrent_gated_delta_rule_fwd,
    install_fla_recurrent_gdn_adapter,
    is_fla_recurrent_gdn_adapter_installed,
    remove_fla_recurrent_gdn_adapter,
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
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_gated_delta_rule_fwd",
    "install_fla_recurrent_gdn_adapter",
    "is_fla_recurrent_gdn_adapter_installed",
    "remove_fla_recurrent_gdn_adapter",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "install_fla_recurrent_kda_adapter",
    "is_fla_recurrent_kda_adapter_installed",
    "remove_fla_recurrent_kda_adapter",
    "install_triton_ascend_kda_adapter",
    "is_triton_ascend_kda_adapter_installed",
    "remove_triton_ascend_kda_adapter",
    "triton_ascend_chunk_kda_fwd",
]
