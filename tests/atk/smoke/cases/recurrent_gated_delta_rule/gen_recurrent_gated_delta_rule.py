"""Generate the reviewed recurrent_gated_delta_rule ATK case matrix.

The committed accuracy matrix is frozen by detailed-design ID:
  * 0-99: RGDR-P001 through RGDR-P100
  * 100-199: RGDR-G001 through RGDR-G100

All positive cases use dimensions aligned to the 32B BF16 transfer block;
unaligned dimensions are invalid and are covered by op_host interception tests.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise

    class CaseGenerator:
        """Fallback base used only by the standalone JSON materializer."""

    class CaseConfig:
        """Fallback marker used only by the standalone JSON materializer."""

    class _FallbackRegistry:
        def register(self, _name):
            return lambda generator: generator

    GENERATOR_REGISTRY = _FallbackRegistry()
    ATK_AVAILABLE = False
else:
    ATK_AVAILABLE = True


OP_NAME = "recurrent_gated_delta_rule"
SEED_BASE = 20260826
DIM_REQUIRED = 128
MAX_SEQUENCE_LENGTH = 8
MAX_HEADS = 256
MAX_STATE_ELEMENTS = 268435456
STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
        }
    },
    "perf": "not_key",
}

EXPECTED_INPUTS = (
    "query",
    "key",
    "value",
    "state",
    "beta",
    "scale",
    "actual_seq_lengths",
    "ssm_state_indices",
    "num_accepted_tokens",
    "g",
    "gk",
)
TENSOR_INPUTS = set(EXPECTED_INPUTS) - {"scale"}
OPTIONAL_TENSORS = {"num_accepted_tokens", "g", "gk"}

STATE_LAYOUTS = {
    "contiguous",
    "noncontiguous",
    "head_padded",
    "block_padded",
    "head_block_padded",
}
INPUT_LAYOUTS = {
    "contiguous",
    "noncontiguous_qkv_beta_g",
    "noncontiguous_gk_metadata",
    "noncontiguous_qk",
    "noncontiguous_v_gates",
    "noncontiguous_all",
}


def _profile(name: str, **overrides) -> dict:
    profile = {
        "name": name,
        "seq_lengths": [2],
        "HK": 1,
        "HV": 1,
        "K": 128,
        "V": 128,
        "gate_mode": "both",
        "state_dtype": "bf16",
        "state_layout": "contiguous",
        "input_layout": "contiguous",
        "data_profile": "random",
        "platform_focus": "all",
        "design_routes": "P+A",
    }
    profile.update(overrides)
    return profile


def _build_positive_profiles() -> list[dict]:
    profiles: list[dict] = []

    def add(name: str, **overrides) -> None:
        profile = _profile(name, **overrides)
        profile["design_id"] = f"RGDR-P{len(profiles) + 1:03d}"
        profile["tags"] = "accuracy,generalization,positive"
        profiles.append(profile)

    # P001-P006: gate and state coverage.
    add("minimal_g_bf16_state", seq_lengths=[1], gate_mode="g", state_dtype="bf16")
    add("minimal_g_bf16_state_alt", seq_lengths=[1], gate_mode="g", design_routes="P+A+D")
    add("two_token_g", gate_mode="g", state_dtype="bf16")
    add("two_token_gk", gate_mode="gk", state_dtype="bf16")
    add("two_token_both", state_dtype="bf16", design_routes="P+A+D")
    add("a2_a3_add_fold_k128", seq_lengths=[3], state_dtype="bf16", platform_focus="ascend910b,ascend910_93")

    # P007-P022: sequence metadata, prefix and accepted tokens.
    add("single_sequence_no_prefix", seq_lengths=[1], gate_mode="g")
    add("single_prefix_token", prefix_tokens=1, seq_lengths=[1], gate_mode="g")
    add("multi_token_prefix", prefix_tokens=3, seq_lengths=[2], gate_mode="g")
    add("two_varlen_sequences", seq_lengths=[2, 1], HK=1, HV=2)
    add("three_increasing_sequences", seq_lengths=[1, 2, 3], HK=1, HV=2)
    add("three_decreasing_sequences", seq_lengths=[3, 2, 1], HK=1, HV=2)
    add("middle_zero_length_sequence", seq_lengths=[2, 0, 1], HK=1, HV=2)
    add("prefix_and_multiple_zero_lengths", prefix_tokens=2, seq_lengths=[0, 2, 0, 1], HK=1, HV=2)
    add("accepted_single_token", seq_lengths=[1], accepted_tokens=[1], gate_mode="g", design_routes="P+A+D")
    add("accepted_sequence_head", seq_lengths=[3], accepted_tokens=[1], gate_mode="g", design_routes="P+A+D")
    add("accepted_sequence_middle", seq_lengths=[3], accepted_tokens=[2], gate_mode="g", design_routes="P+A+D")
    add("accepted_sequence_tail", seq_lengths=[3], accepted_tokens=[3], gate_mode="g", design_routes="P+A+D")
    add("accepted_tokens_gqa", seq_lengths=[3, 2, 1], accepted_tokens=[2, 1, 1], HK=2, HV=4, gate_mode="g")
    add("prefix_and_accepted", prefix_tokens=2, seq_lengths=[2, 3], accepted_tokens=[2, 3], HK=1, HV=2)
    add("max_length_accepted_ends", seq_lengths=[8, 8], accepted_tokens=[1, 8], HK=1, HV=2)
    add("complex_metadata_four_routes", prefix_tokens=1, seq_lengths=[1, 2, 4], accepted_tokens=[1, 2, 3], HK=2, HV=4, design_routes="P+A+D+F")

    # P023: the only supported key/value dimension and UB profile.
    dimensions = [
        (128, 128, "dims_128_128"),
    ]
    for key_dim, value_dim, name in dimensions:
        add(name, K=key_dim, V=value_dim, state_dtype="bf16")

    # P024-P039: head mapping and GVA basics.
    head_shapes = [
        (1, 1, "heads_1_1", "P+A+D"),
        (1, 2, "heads_1_2", "P+A"),
        (2, 4, "heads_2_4", "P+A"),
        (3, 6, "heads_3_6", "P+A"),
        (1, 3, "heads_1_3", "P+A"),
        (2, 6, "heads_2_6", "P+A"),
        (1, 4, "heads_1_4", "P+A"),
        (2, 8, "heads_2_8", "P+A"),
        (4, 8, "heads_4_8", "P+A"),
        (8, 16, "heads_8_16", "P+A"),
        (16, 64, "heads_16_64", "P+A"),
        (32, 96, "heads_32_96", "P+A"),
        (48, 96, "heads_48_96", "P+A"),
        (64, 128, "heads_64_128", "P+A"),
        (1, 256, "heads_1_256", "P+A"),
        (256, 256, "heads_256_256", "P+A"),
    ]
    for key_heads, value_heads, name, routes in head_shapes:
        add(name, HK=key_heads, HV=value_heads, design_routes=routes, data_profile="traceable_gva")

    # P040-P055: state layout and state-index mapping.
    add("state_bf16_contiguous", gate_mode="g", state_dtype="bf16")
    add("state_bf16_contiguous_alt", gate_mode="g")
    add("state_unused_blocks", gate_mode="g", block_num=6, state_indices=[0, 1])
    add("state_permuted_indices", seq_lengths=[3], gate_mode="g", block_num=6, state_indices=[1, 2, 0])
    add("state_head_padding", HK=2, HV=4, state_layout="head_padded", design_routes="P+A+D+F")
    add("state_block_padding", seq_lengths=[2, 1], HK=1, HV=2, state_layout="block_padded", design_routes="P+A+D+F")
    add("state_head_block_padding", seq_lengths=[2, 1], HK=2, HV=4, state_layout="head_block_padded", design_routes="P+A+D+F")
    add("state_noncontiguous_bf16_alt", HK=2, HV=4, state_layout="noncontiguous", design_routes="P+A+D+F")
    add("state_indices_reversed", seq_lengths=[3], state_indices=[2, 1, 0])
    add("state_indices_permuted_per_sequence", seq_lengths=[2, 2], state_indices=[1, 0, 3, 2], HK=1, HV=2)
    add("accepted_permuted_state_index", seq_lengths=[3], accepted_tokens=[2], block_num=6, state_indices=[1, 2, 0])
    add("disjoint_sequence_state_blocks", seq_lengths=[2, 2], block_num=6, state_indices=[0, 1, 3, 2], HK=1, HV=2)
    add("rotated_state_indices", seq_lengths=[3], block_num=3, state_indices=[1, 2, 0])
    add("zero_length_without_state_read", seq_lengths=[2, 0, 1], HK=1, HV=2)
    add("functional_contiguous_state", HK=2, HV=4, design_routes="D+F")
    add("functional_padded_state", HK=2, HV=4, state_layout="head_block_padded", design_routes="D+F")

    # P056-P070: platform, route and regression representatives. ATK executes
    # the stable Python route; design_routes records the originating matrix row.
    add("a2_baseline_matrix", seq_lengths=[8], state_dtype="bf16", platform_focus="ascend910b", design_routes="P")
    add("a3_baseline_matrix", seq_lengths=[3, 2, 1], accepted_tokens=[2, 1, 1], HK=2, HV=4, gate_mode="g", platform_focus="ascend910_93", design_routes="P")
    add("aclnn_example_shape", seq_lengths=[2], HK=2, HV=4, design_routes="A")
    add("fast_mutable_baseline_shape", seq_lengths=[2], HK=2, HV=4, design_routes="D")
    add("fast_functional_baseline_shape", seq_lengths=[2], HK=2, HV=4, state_layout="head_padded", design_routes="F")
    add("four_route_g_bf16_shape", gate_mode="g", state_dtype="bf16", design_routes="P+A+D+F")
    add("four_route_gk_bf16_shape", gate_mode="gk", design_routes="P+A+D+F")
    add("four_route_both_gva3_varlen", seq_lengths=[2, 1], HK=2, HV=6, design_routes="P+A+D+F")
    add("four_route_accepted_prefix_gva2", prefix_tokens=1, seq_lengths=[2, 3], accepted_tokens=[1, 3], HK=2, HV=4, design_routes="P+A+D+F")
    add("noncontiguous_qkv_beta_g", HK=2, HV=4, gate_mode="g", input_layout="noncontiguous_qkv_beta_g", design_routes="P")
    add("noncontiguous_gk_metadata", seq_lengths=[2, 1], HK=2, HV=4, input_layout="noncontiguous_gk_metadata", design_routes="P")
    add("nondefault_stream_shape", HK=32, HV=96, platform_focus="all", design_routes="P", stream_mode="nondefault")
    add("reuse_state_two_calls", HK=2, HV=4, repeat_calls=2, design_routes="P")
    add("independent_stream_state_shape", seq_lengths=[2, 1], HK=2, HV=4, design_routes="P", stream_mode="independent")
    add("accepted_tokens_gqa_regression", seq_lengths=[3, 2, 1], accepted_tokens=[2, 1, 1], HK=2, HV=4, gate_mode="g", design_routes="P+A+D+F")

    # P071-P082: gate, state layout and input layout cross coverage.
    add("bf16_state_head_padding_g", HK=2, HV=4, gate_mode="g", state_dtype="bf16", state_layout="head_padded")
    add("bf16_state_block_padding_gk", seq_lengths=[2, 1], HK=2, HV=4, gate_mode="gk", state_dtype="bf16", state_layout="block_padded")
    add("bf16_state_head_block_padding_both", HK=2, HV=6, state_dtype="bf16", state_layout="head_block_padded")
    add("bf16_state_noncontiguous_both", HK=2, HV=8, state_dtype="bf16", state_layout="noncontiguous")
    add("bf16_state_head_padding_gk_alt", HK=2, HV=6, gate_mode="gk", state_layout="head_padded")
    add("bf16_state_block_padding_both_alt", seq_lengths=[2, 1], HK=2, HV=8, state_layout="block_padded")
    add("bf16_state_noncontiguous_g_alt", HK=4, HV=8, gate_mode="g", state_layout="noncontiguous")
    add("noncontiguous_qk_g", HK=2, HV=4, gate_mode="g", input_layout="noncontiguous_qk")
    add("noncontiguous_v_gates_gk", HK=2, HV=6, gate_mode="gk", input_layout="noncontiguous_v_gates")
    add("noncontiguous_all_both", seq_lengths=[2, 1], HK=2, HV=8, input_layout="noncontiguous_all")
    add("head_padding_noncontiguous_qkv", HK=2, HV=4, state_layout="head_padded", input_layout="noncontiguous_qkv_beta_g")
    add("accepted_noncontiguous_gk_metadata", seq_lengths=[3], accepted_tokens=[2], HK=2, HV=6, gate_mode="gk", input_layout="noncontiguous_gk_metadata")

    # P083-P091: longer metadata chains, index permutations and scale values.
    add("sixteen_single_token_sequences", seq_lengths=[1] * 16, HK=2, HV=4, gate_mode="g")
    add("alternating_zero_length_sequences", seq_lengths=[1, 0] * 8, HK=2, HV=4, gate_mode="gk")
    add("long_prefix_max_mtp", prefix_tokens=8, seq_lengths=[8], HK=2, HV=4)
    add("eight_max_mtp_sequences", seq_lengths=[8] * 8, HK=1, HV=2, state_dtype="bf16")
    add("increasing_lengths_and_accepted", seq_lengths=list(range(1, 9)), accepted_tokens=list(range(1, 9)), HK=2, HV=4)
    add("disjoint_state_across_batches", seq_lengths=[1] * 8, block_num=8, state_indices=[7, 0, 6, 1, 5, 2, 4, 3], HK=2, HV=4, gate_mode="g")
    add("prefix_accepted_permuted_indices", prefix_tokens=4, seq_lengths=[2, 3], accepted_tokens=[1, 3], block_num=10, state_indices=[8, 7, 6, 5, 0, 2, 4, 1, 3], HK=2, HV=4)
    add("unit_scale", seq_lengths=[4], HK=2, HV=4, scale=1.0, gate_mode="g")
    add("small_scale", seq_lengths=[4], HK=2, HV=4, scale=0.03125, gate_mode="gk")

    # P092-P096: additional divisible head mappings.
    add("heads_5_10", HK=5, HV=10, data_profile="traceable_gva")
    add("heads_7_21", HK=7, HV=21, data_profile="traceable_gva")
    add("heads_12_48", HK=12, HV=48, data_profile="traceable_gva")
    add("heads_25_100", HK=25, HV=100, data_profile="traceable_gva")
    add("heads_128_256", seq_lengths=[1], HK=128, HV=256, state_dtype="bf16", data_profile="traceable_gva")

    # P097-P100: repeated calls and numerical profiles.
    add("repeat_two_calls_bf16_state", HK=2, HV=4, state_dtype="bf16", repeat_calls=2)
    add("repeat_three_calls_bf16_state", seq_lengths=[1], HK=2, HV=4, gate_mode="g", repeat_calls=3)
    add("per_head_gate_and_beta", HK=4, HV=8, gate_mode="g", gate_profile="per_head", beta_profile="per_head")
    add("strong_decay_accepted_padded_state", seq_lengths=[4, 2], accepted_tokens=[3, 1], HK=2, HV=6, gate_profile="strong_decay", state_layout="head_padded")

    if len(profiles) != 100:
        raise AssertionError(f"expected 100 P profiles, got {len(profiles)}")
    return profiles


def _build_gva_profiles() -> list[dict]:
    profiles: list[dict] = []

    def add(name: str, **overrides) -> None:
        overrides.setdefault("HK", 2)
        overrides.setdefault("HV", 4)
        overrides.setdefault("data_profile", "traceable_gva")
        profile = _profile(name, **overrides)
        profile["design_id"] = f"RGDR-G{len(profiles) + 1:03d}"
        profile["tags"] = "accuracy,generalization,gva,positive"
        profiles.append(profile)

    # G001-G016: mapping and group sizes.
    mappings = [
        (1, 2, "gva_1_2", "all", "P+A+D"),
        (2, 4, "gva_2_4", "all", "P+A"),
        (3, 6, "gva_3_6", "all", "P+A"),
        (48, 96, "gva_48_96", "ascend950", "P+A"),
        (64, 128, "gva_64_128", "all", "P+A"),
        (1, 3, "gva_1_3", "all", "P+A+D"),
        (2, 6, "gva_2_6", "ascend950", "P+A"),
        (32, 96, "gva_32_96", "ascend950", "P+A"),
        (1, 4, "gva_1_4", "all", "P+A"),
        (2, 8, "gva_2_8", "all", "P+A+D"),
        (24, 96, "gva_24_96", "ascend950", "P+A"),
        (1, 8, "gva_1_8", "all", "P+A"),
        (6, 96, "gva_6_96", "ascend950", "P+A"),
        (3, 96, "gva_3_96", "ascend950", "P+A"),
        (1, 256, "gva_1_256", "all", "P+A"),
        (256, 256, "gva_256_256", "all", "P+A+D"),
    ]
    for key_heads, value_heads, name, platform, routes in mappings:
        add(name, HK=key_heads, HV=value_heads, platform_focus=platform, design_routes=routes)

    # G017-G032: gate and state dtype.
    add("gva_g_bf16_state", HK=2, HV=8, gate_mode="g", state_dtype="bf16")
    add("gva_g_bf16_state_alt", HK=2, HV=8, gate_mode="g")
    add("gva_gk_bf16_state", HK=2, HV=8, gate_mode="gk", state_dtype="bf16")
    add("gva_gk_bf16_state_alt", HK=2, HV=8, gate_mode="gk")
    add("gva_both_bf16_state", HK=2, HV=8, state_dtype="bf16")
    add("gva_both_bf16_state_alt", HK=2, HV=8)
    add("gva_per_head_g", HK=2, HV=6, gate_mode="g", gate_profile="per_head")
    add("gva_gk_column_pulse", HK=2, HV=6, gate_mode="gk", gate_profile="column_pulse")
    add("gva_near_zero_g", HK=32, HV=96, gate_mode="g", gate_profile="near_zero", platform_focus="ascend950")
    add("gva_strong_decay_g", HK=32, HV=96, gate_mode="g", gate_profile="strong_decay", platform_focus="ascend950")
    add("gva_near_zero_gk", HK=24, HV=96, gate_mode="gk", gate_profile="near_zero", platform_focus="ascend950")
    add("gva_strong_decay_gk", HK=24, HV=96, gate_mode="gk", gate_profile="strong_decay", platform_focus="ascend950")
    add("gva_per_head_beta", HK=1, HV=8, beta_profile="per_head")
    add("gva_state_pulse_hv2", HK=2, HV=6, state_profile="pulse_hv2")
    add("gva_state_pulse_hv3", HK=2, HV=6, state_profile="pulse_hv3")
    add("gva_bf16_state_pair", HK=48, HV=96, state_profile="traceable")

    # G033-G048: sequence metadata, accepted tokens and prefix.
    add("gva_single_token", seq_lengths=[1], HK=2, HV=6)
    add("gva_two_tokens", HK=2, HV=6)
    add("gva_max_mtp", seq_lengths=[8], HK=2, HV=6)
    add("gva_two_varlen_sequences", seq_lengths=[2, 1], HK=2, HV=8)
    add("gva_three_varlen_sequences", seq_lengths=[1, 2, 3], HK=2, HV=6)
    add("gva_zero_length_sequence", seq_lengths=[2, 0, 1], HK=2, HV=8)
    add("gva_prefix_varlen", prefix_tokens=2, seq_lengths=[1, 2], HK=2, HV=8)
    add("gva_prefix_multiple_zero_lengths", prefix_tokens=4, seq_lengths=[0, 2, 0, 1], HK=2, HV=6)
    add("gva_accepted_head", seq_lengths=[3], accepted_tokens=[1], HK=2, HV=6, design_routes="P+A+D")
    add("gva_accepted_middle", seq_lengths=[3], accepted_tokens=[2], HK=2, HV=6, design_routes="P+A+D")
    add("gva_accepted_tail", seq_lengths=[3], accepted_tokens=[3], HK=2, HV=6, design_routes="P+A+D")
    add("gva_case4_metadata", seq_lengths=[3, 2, 1], accepted_tokens=[2, 1, 1], HK=2, HV=4)
    add("gva_a5_max_chain_accepted", prefix_tokens=1, seq_lengths=[8, 8], accepted_tokens=[1, 8], HK=32, HV=96, platform_focus="ascend950")
    add("gva_accepted_traceable_state", seq_lengths=[3], accepted_tokens=[2], HK=2, HV=6, state_profile="traceable")
    add("gva_disjoint_permuted_blocks", seq_lengths=[2, 2], block_num=10, state_indices=[1, 3, 0, 2], HK=2, HV=8)
    add("gva_complex_metadata", prefix_tokens=1, seq_lengths=[2, 3], accepted_tokens=[1, 3], HK=24, HV=96, design_routes="P+A+D+F")

    # G049: aligned key/value dimensions and UB slicing at the supported 128 dimension.
    gva_dimensions = [
        (128, 128, 32, 96, "gva_dims_128_128", "all"),
    ]
    for key_dim, value_dim, key_heads, value_heads, name, platform in gva_dimensions:
        add(name, K=key_dim, V=value_dim, HK=key_heads, HV=value_heads, platform_focus=platform)

    # G050-G065: state layout, indices and route representatives.
    add("gva_state_bf16_contiguous", HK=2, HV=8, state_dtype="bf16")
    add("gva_state_bf16_contiguous_alt", HK=2, HV=8)
    add("gva_state_head_padding_bf16", HK=2, HV=6, state_dtype="bf16", state_layout="head_padded", design_routes="P+A+D+F")
    add("gva_state_head_padding_bf16_alt", HK=2, HV=6, state_layout="head_padded", design_routes="P+A+D+F")
    add("gva_state_block_padding", seq_lengths=[2, 1], HK=2, HV=8, state_layout="block_padded", design_routes="P+A+D+F")
    add("gva_state_head_block_padding", HK=32, HV=96, state_layout="head_block_padded", design_routes="P+A+D+F")
    add("gva_swapped_state_indices", block_num=4, state_indices=[1, 0], HK=2, HV=8)
    add("gva_reversed_state_indices", state_indices=[1, 0], HK=2, HV=6)
    add("gva_rotated_state_indices", block_num=2, state_indices=[1, 0], HK=2, HV=8)
    add("gva_accepted_permuted_index", seq_lengths=[3], accepted_tokens=[2], state_indices=[2, 0, 1], HK=2, HV=6)
    add("gva_three_route_shape", HK=2, HV=8, design_routes="P+A+D")
    add("gva_mutable_functional_shape", HK=2, HV=6, state_layout="head_padded", design_routes="D+F")
    add("gva_noncontiguous_qk", HK=2, HV=8, input_layout="noncontiguous_qk", design_routes="P")
    add("gva_noncontiguous_v_gates", HK=2, HV=8, input_layout="noncontiguous_v_gates", design_routes="P")
    add("gva_nondefault_stream_shape", HK=32, HV=96, stream_mode="nondefault", design_routes="P")
    add("gva_all_complex_views", HK=24, HV=96, state_layout="head_block_padded", input_layout="noncontiguous_all", design_routes="P+A+D+F")

    # G066-G075: additional GVA ratios and upper head-count boundaries.
    add("gva_5_10", HK=5, HV=10, gate_mode="g")
    add("gva_7_14", HK=7, HV=14, gate_mode="gk")
    add("gva_10_20", HK=10, HV=20)
    add("gva_12_36", HK=12, HV=36)
    add("gva_16_48", HK=16, HV=48, gate_mode="g")
    add("gva_25_100", HK=25, HV=100, gate_mode="gk")
    add("gva_32_128", HK=32, HV=128)
    add("gva_64_256", seq_lengths=[1], HK=64, HV=256, state_dtype="bf16")
    add("gva_128_256", seq_lengths=[1], HK=128, HV=256, gate_mode="g", state_dtype="bf16")
    add("gva_4_256", seq_lengths=[1], HK=4, HV=256, gate_mode="gk", state_dtype="bf16")

    # G076-G083: gate, state dtype and numerical-profile cross coverage.
    add("gva_g_bf16_head_padding", HK=4, HV=12, gate_mode="g", state_dtype="bf16", state_layout="head_padded")
    add("gva_g_bf16_block_padding_alt", seq_lengths=[2, 1], HK=4, HV=12, gate_mode="g", state_layout="block_padded")
    add("gva_gk_bf16_head_block_padding", HK=6, HV=18, gate_mode="gk", state_dtype="bf16", state_layout="head_block_padded")
    add("gva_gk_bf16_noncontiguous_state_alt", HK=6, HV=18, gate_mode="gk", state_layout="noncontiguous")
    add("gva_both_bf16_near_zero", HK=8, HV=24, state_dtype="bf16", gate_profile="near_zero")
    add("gva_both_bf16_strong_decay_alt", HK=8, HV=24, gate_profile="strong_decay")
    add("gva_per_head_gate_and_beta", HK=4, HV=12, gate_mode="g", gate_profile="per_head", beta_profile="per_head")
    add("gva_gk_pulse_traceable_state", HK=6, HV=18, gate_mode="gk", gate_profile="column_pulse", state_profile="traceable")

    # G084-G091: long varlen, accepted-token and state-index chains.
    add("gva_sixteen_single_token_sequences", seq_lengths=[1] * 16, HK=4, HV=12)
    add("gva_alternating_zero_length_sequences", seq_lengths=[1, 0] * 8, HK=4, HV=12)
    add("gva_long_prefix_max_mtp", prefix_tokens=8, seq_lengths=[8], HK=4, HV=12)
    add("gva_increasing_lengths_accepted", seq_lengths=list(range(1, 9)), accepted_tokens=list(range(1, 9)), HK=4, HV=12)
    add("gva_eight_max_mtp_accepted", seq_lengths=[8] * 8, accepted_tokens=list(range(1, 9)), HK=2, HV=8, state_dtype="bf16")
    add("gva_interleaved_unique_state", seq_lengths=[2] * 4, block_num=8, state_indices=[0, 4, 1, 5, 2, 6, 3, 7], HK=4, HV=12)
    add("gva_permuted_state_chain", seq_lengths=[4, 3, 2, 1], block_num=12, state_indices=[9, 0, 8, 1, 7, 2, 6, 3, 5, 4], HK=4, HV=12)
    add("gva_prefix_accepted_complex_chain", prefix_tokens=4, seq_lengths=[4, 3, 2, 1], accepted_tokens=[2, 3, 1, 1], HK=24, HV=96)

    # G092-G099: combined state and input views plus repeat calls.
    add("gva_bf16_head_padding_noncontiguous_qk", HK=4, HV=12, state_dtype="bf16", state_layout="head_padded", input_layout="noncontiguous_qk")
    add("gva_bf16_block_padding_noncontiguous_v_alt", HK=4, HV=12, state_layout="block_padded", input_layout="noncontiguous_v_gates")
    add("gva_bf16_head_block_noncontiguous_all", HK=4, HV=12, state_dtype="bf16", state_layout="head_block_padded", input_layout="noncontiguous_all")
    add("gva_bf16_noncontiguous_state_and_qkv_alt", HK=4, HV=12, state_layout="noncontiguous", input_layout="noncontiguous_qkv_beta_g")
    add("gva_accepted_noncontiguous_metadata", seq_lengths=[3], accepted_tokens=[2], HK=4, HV=12, gate_mode="gk", input_layout="noncontiguous_gk_metadata")
    add("gva_head_padding_repeat_two", HK=4, HV=12, state_layout="head_padded", repeat_calls=2)
    add("gva_block_padding_repeat_three", seq_lengths=[1], HK=4, HV=12, state_layout="block_padded", repeat_calls=3)
    add("gva_large_complex_views", HK=16, HV=48, state_layout="head_block_padded", input_layout="noncontiguous_all")

    # G100: combined regression representative.
    add("gva_full_regression_chain", prefix_tokens=1, seq_lengths=[8, 4, 2, 1], accepted_tokens=[5, 3, 1, 1], HK=8, HV=24, state_dtype="bf16", state_layout="head_block_padded", input_layout="noncontiguous_all", design_routes="P+A+D+F")

    if len(profiles) != 100:
        raise AssertionError(f"expected 100 G profiles, got {len(profiles)}")
    return profiles


def _finalize(profile: dict, case_id: int) -> dict:
    spec = deepcopy(profile)
    prefix_tokens = int(spec.get("prefix_tokens", 0))
    seq_lengths = [int(value) for value in spec["seq_lengths"]]
    total_tokens = prefix_tokens + sum(seq_lengths)
    state_indices = [
        int(value) for value in spec.get("state_indices", range(total_tokens))
    ]
    spec.update(
        {
            "op": OP_NAME,
            "case_id": case_id,
            "seed": SEED_BASE + case_id,
            "route": "ascendc",
            "soc": "all",
            "dtype": "bf16",
            "state_dtype": "bf16",
            "B": len(seq_lengths),
            "T": total_tokens,
            "block_num": max(total_tokens, int(spec.get("block_num", total_tokens))),
            "scale": float(spec.get("scale", 1.0 / math.sqrt(spec["K"]))),
            "seq_lengths": seq_lengths,
            "state_indices": state_indices,
        }
    )
    return spec


def _validate_specs(specs: list[dict]) -> None:
    positive_count = sum(str(spec["design_id"]).startswith("RGDR-P") for spec in specs)
    gva_count = sum(str(spec["design_id"]).startswith("RGDR-G") for spec in specs)
    expected_ids = [f"RGDR-P{index:03d}" for index in range(1, positive_count + 1)]
    expected_ids += [f"RGDR-G{index:03d}" for index in range(1, gva_count + 1)]
    actual_ids = [str(spec["design_id"]) for spec in specs]
    if actual_ids != expected_ids:
        raise ValueError("detailed-design IDs are missing, duplicated or out of order")
    names = [str(spec["name"]) for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError("case names must be unique")

    for case_id, spec in enumerate(specs):
        if int(spec["case_id"]) != case_id:
            raise ValueError(f"{spec['design_id']}: non-contiguous case_id")
        seq_lengths = [int(value) for value in spec["seq_lengths"]]
        if not seq_lengths or any(value < 0 or value > 8 for value in seq_lengths):
            raise ValueError(f"{spec['design_id']}: seq_lengths must be in [0, 8]")
        if int(spec["T"]) <= 0:
            raise ValueError(f"{spec['design_id']}: T must be positive")
        prefix_tokens = int(spec.get("prefix_tokens", 0))
        if not 0 <= prefix_tokens <= int(spec["T"]):
            raise ValueError(f"{spec['design_id']}: prefix_tokens must be in [0, T]")
        if prefix_tokens + sum(seq_lengths) != int(spec["T"]):
            raise ValueError(
                f"{spec['design_id']}: prefix_tokens + sum(seq_lengths) must equal T"
            )
        if int(spec["block_num"]) <= 0:
            raise ValueError(f"{spec['design_id']}: block_num must be positive")
        if not (1 <= int(spec["HK"]) <= int(spec["HV"]) <= 256):
            raise ValueError(f"{spec['design_id']}: invalid HK/HV range")
        if int(spec["HV"]) % int(spec["HK"]) != 0:
            raise ValueError(f"{spec['design_id']}: HV must be divisible by HK")
        if int(spec["K"]) != DIM_REQUIRED or int(spec["V"]) != DIM_REQUIRED:
            raise ValueError(f"{spec['design_id']}: K/V must equal {DIM_REQUIRED}")
        if spec["gate_mode"] not in {"g", "gk", "both"}:
            raise ValueError(f"{spec['design_id']}: invalid gate_mode")
        if spec["state_dtype"] != "bf16":
            raise ValueError(f"{spec['design_id']}: state_dtype must be bf16")
        if spec["state_layout"] not in STATE_LAYOUTS:
            raise ValueError(f"{spec['design_id']}: invalid state_layout")
        if spec["input_layout"] not in INPUT_LAYOUTS:
            raise ValueError(f"{spec['design_id']}: invalid input_layout")
        state_indices = [int(value) for value in spec["state_indices"]]
        if len(state_indices) != int(spec["T"]):
            raise ValueError(f"{spec['design_id']}: state_indices length must equal T")
        if sorted(state_indices) != list(range(int(spec["T"]))):
            raise ValueError(
                f"{spec['design_id']}: state_indices must be a permutation of [0, T)"
            )
        accepted = spec.get("accepted_tokens")
        if accepted is not None:
            accepted = [int(value) for value in accepted]
            if len(accepted) != len(seq_lengths):
                raise ValueError(f"{spec['design_id']}: accepted_tokens length must equal B")
            if any(value < 1 or value > seq_lengths[index] for index, value in enumerate(accepted)):
                raise ValueError(f"{spec['design_id']}: accepted token out of range")


def build_specs() -> list[dict]:
    profiles = _build_positive_profiles() + _build_gva_profiles()
    specs = [_finalize(profile, case_id) for case_id, profile in enumerate(profiles)]
    _validate_specs(specs)
    return specs


def _spec(index: int) -> dict:
    specs = build_specs()
    if index < 0 or index >= len(specs):
        raise IndexError(f"case index {index} is outside [0, {len(specs)})")
    return deepcopy(specs[index])


def _case_shapes(spec: dict) -> dict[str, list[int]]:
    total_tokens = int(spec["T"])
    key_heads = int(spec["HK"])
    value_heads = int(spec["HV"])
    key_dim = int(spec["K"])
    value_dim = int(spec["V"])
    return {
        "query": [total_tokens, key_heads, key_dim],
        "key": [total_tokens, key_heads, key_dim],
        "value": [total_tokens, value_heads, value_dim],
        "state": [int(spec["block_num"]), value_heads, value_dim, key_dim],
        "beta": [total_tokens, value_heads],
        "actual_seq_lengths": [len(spec["seq_lengths"]) + 1],
        "ssm_state_indices": [total_tokens],
        "num_accepted_tokens": [len(spec["seq_lengths"])],
        "g": [total_tokens, value_heads],
        "gk": [total_tokens, value_heads, key_dim],
    }


def _tensor_present(spec: dict, name: str) -> bool:
    if name == "num_accepted_tokens":
        return "accepted_tokens" in spec
    if name == "g":
        return spec["gate_mode"] in {"g", "both"}
    if name == "gk":
        return spec["gate_mode"] in {"gk", "both"}
    return True


def _tensor_dtype(spec: dict, name: str) -> str:
    if name in {"actual_seq_lengths", "ssm_state_indices", "num_accepted_tokens"}:
        return "int32_fixed" if _tensor_present(spec, name) else "int32"
    if name == "state":
        return str(spec["state_dtype"])
    if name in {"g", "gk"}:
        return "fp32"
    return "bf16"


def _fixed_tensor_values(spec: dict, name: str) -> list[int]:
    if name == "actual_seq_lengths":
        return [int(spec.get("prefix_tokens", 0)), *map(int, spec["seq_lengths"])]
    if name == "ssm_state_indices":
        return [int(value) for value in spec["state_indices"]]
    if name == "num_accepted_tokens":
        return [int(value) for value in spec["accepted_tokens"]]
    raise ValueError(f"{name} is not a fixed integer tensor")


def _tensor_range(spec: dict, name: str):
    if name in {"actual_seq_lengths", "ssm_state_indices", "num_accepted_tokens"}:
        return _fixed_tensor_values(spec, name)
    if name in {"query", "key", "value"}:
        return {"name": "nd", "mean": [0.0], "std": [0.05]}
    if name == "state":
        return {"name": "nd", "mean": [0.0], "std": [0.01]}
    if name == "beta":
        return [0.1, 0.9]
    if name in {"g", "gk"}:
        gate_profile = str(spec.get("gate_profile", "random"))
        if gate_profile == "near_zero":
            return [-0.0001, -0.000001]
        if gate_profile == "strong_decay":
            return [-2.0, -0.5]
        return [-0.02, -0.001]
    raise ValueError(f"unhandled tensor input: {name}")


def _input_name(item) -> str:
    config = item[0] if isinstance(item, list) else item
    return str(config.name)


def _configure_input(config, spec: dict, name: str) -> None:
    config.backward = False
    config.align_32B = None
    config.outlier_values = None
    if name == "scale":
        config.type = "attr"
        config.required = True
        config.dtype = "float"
        config.shape = None
        config.range_values = float(spec["scale"])
        return

    config.type = "tensor"
    config.required = name not in OPTIONAL_TENSORS
    config.dtype = _tensor_dtype(spec, name)
    config.shape = _case_shapes(spec)[name]
    config.range_values = (
        _tensor_range(spec, name) if _tensor_present(spec, name) else "null"
    )


def _case_name(case_id: int, spec: dict) -> str:
    return (
        f"{OP_NAME}_{case_id:04d}_{spec['design_id']}_{spec['name']}_"
        f"t{spec['T']}_hk{spec['HK']}_hv{spec['HV']}"
    )


def _configure_case(case_config, spec: dict, case_id: int):
    actual_inputs = [_input_name(item) for item in case_config.inputs]
    if actual_inputs != list(EXPECTED_INPUTS):
        raise ValueError(
            "YAML input order no longer matches the recurrent direct-input contract: "
            f"expected={list(EXPECTED_INPUTS)}, actual={actual_inputs}"
        )
    for item in case_config.inputs:
        config = item[0] if isinstance(item, list) else item
        _configure_input(config, spec, str(config.name))

    case_config.id = case_id
    case_config.default_seed = int(spec["seed"])
    case_config.name = _case_name(case_id, spec)
    case_config.aclnn_name = "RecurrentGatedDeltaRule"
    case_config.api_type = f"executor_{OP_NAME}"
    case_config.expected_error_msg = ""
    case_config.backward = False
    case_config.outputs = None
    case_config.save_name = OP_NAME
    return case_config


def _input_payload(spec: dict, name: str) -> dict:
    if name == "scale":
        return {
            "name": name,
            "type": "attr",
            "required": True,
            "dtype": "float",
            "shape": None,
            "range_values": float(spec["scale"]),
            "backward": False,
        }
    return {
        "name": name,
        "type": "tensor",
        "required": name not in OPTIONAL_TENSORS,
        "dtype": _tensor_dtype(spec, name),
        "shape": _case_shapes(spec)[name],
        "range_values": (
            _tensor_range(spec, name) if _tensor_present(spec, name) else "null"
        ),
        "backward": False,
    }


def _case_payload(case_id: int, spec: dict) -> dict:
    inputs = [_input_payload(spec, name) for name in EXPECTED_INPUTS]
    return {
        "id": case_id,
        "default_seed": spec["seed"],
        "name": _case_name(case_id, spec),
        "aclnn_name": "RecurrentGatedDeltaRule",
        "version": "v2.1",
        "api": "pytorch",
        "api_type": f"executor_{OP_NAME}",
        "expected_error_msg": "",
        "backward": False,
        "standard": deepcopy(STANDARD),
        "outputs": None,
        "inputs": inputs,
        "save_name": OP_NAME,
    }


def build_cases() -> list:
    if not ATK_AVAILABLE:
        raise RuntimeError("ATK is required to instantiate CaseConfig objects.")
    return [
        CaseConfig(**_case_payload(case_id, spec))
        for case_id, spec in enumerate(build_specs())
    ]


def _generalized_inputs(case_config) -> dict[str, object]:
    inputs = {}
    for item in case_config.inputs:
        config = item[0] if isinstance(item, list) else item
        inputs[str(config.name)] = config
    missing = set(EXPECTED_INPUTS) - inputs.keys()
    if missing:
        raise ValueError(f"missing YAML inputs: {sorted(missing)}")
    return inputs


def _select_value_heads(
    key_heads: int, requested_heads: int, max_value_heads: int
) -> int:
    candidates = range(key_heads, max_value_heads + 1, key_heads)
    return min(candidates, key=lambda value: (abs(value - requested_heads), value))


def _generalized_seq_lengths(total_tokens: int, requested_entries: int) -> list[int]:
    batch_count = min(max(requested_entries - 1, 1), total_tokens)
    min_prefix = max(0, total_tokens - batch_count * MAX_SEQUENCE_LENGTH)
    max_prefix = total_tokens - batch_count
    prefix_tokens = random.randint(min_prefix, max_prefix)
    remaining = total_tokens - prefix_tokens
    seq_lengths = []
    for index in range(batch_count):
        remaining_slots = batch_count - index - 1
        min_length = max(1, remaining - remaining_slots * MAX_SEQUENCE_LENGTH)
        max_length = min(MAX_SEQUENCE_LENGTH, remaining - remaining_slots)
        length = random.randint(min_length, max_length)
        seq_lengths.append(length)
        remaining -= length
    return [prefix_tokens, *seq_lengths]


def _tensor_is_missing(config) -> bool:
    value = config.range_values
    return value is None or (isinstance(value, str) and value.lower() == "null")


def _validate_generalized_case(inputs: dict[str, object]) -> None:
    total_tokens, key_heads, key_dim = map(int, inputs["query"].shape)
    value_tokens, value_heads, value_dim = map(int, inputs["value"].shape)
    block_num, state_heads, state_value_dim, state_key_dim = map(
        int, inputs["state"].shape
    )
    if total_tokens <= 0 or block_num <= 0:
        raise ValueError("T and BlockNum must be positive")
    if not 0 < key_heads <= MAX_HEADS or not 0 < value_heads <= MAX_HEADS:
        raise ValueError("Nk and Nv must be in [1, 256]")
    if key_dim != DIM_REQUIRED or value_dim != DIM_REQUIRED:
        raise ValueError(f"Dk and Dv must equal {DIM_REQUIRED}")
    if any(
        str(inputs[name].dtype).lower() != "bf16"
        for name in ("query", "key", "value", "state", "beta")
    ):
        raise ValueError("query, key, value, state and beta must use bf16")
    if value_heads % key_heads != 0:
        raise ValueError("Nv must be divisible by Nk")
    if inputs["key"].shape != [total_tokens, key_heads, key_dim]:
        raise ValueError("query and key shapes must match")
    if value_tokens != total_tokens:
        raise ValueError("query and value must use the same T")
    if [state_heads, state_value_dim, state_key_dim] != [
        value_heads,
        value_dim,
        key_dim,
    ]:
        raise ValueError("state shape must be (BlockNum, Nv, Dv, Dk)")
    if inputs["beta"].shape != [total_tokens, value_heads]:
        raise ValueError("beta shape must be (T, Nv)")

    actual_seq_lengths = [
        int(value) for value in inputs["actual_seq_lengths"].range_values
    ]
    prefix_tokens, seq_lengths = actual_seq_lengths[0], actual_seq_lengths[1:]
    if inputs["actual_seq_lengths"].shape != [len(actual_seq_lengths)]:
        raise ValueError("actualSeqLengths shape must be (B+1,)")
    if not 0 <= prefix_tokens <= total_tokens:
        raise ValueError("prefix length must be in [0, T]")
    if any(length < 0 or length > MAX_SEQUENCE_LENGTH for length in seq_lengths):
        raise ValueError("sequence lengths must be in [0, 8]")
    if prefix_tokens + sum(seq_lengths) != total_tokens:
        raise ValueError("prefix length plus sequence lengths must equal T")

    state_indices = [
        int(value) for value in inputs["ssm_state_indices"].range_values
    ]
    if inputs["ssm_state_indices"].shape != [total_tokens]:
        raise ValueError("ssmStateIndices shape must be (T,)")
    if sorted(state_indices) != list(range(total_tokens)):
        raise ValueError("ssmStateIndices must be a permutation of [0, T)")
    if any(index >= block_num for index in state_indices):
        raise ValueError("ssmStateIndices values must be less than BlockNum")

    accepted_tokens = [
        int(value) for value in inputs["num_accepted_tokens"].range_values
    ]
    if inputs["num_accepted_tokens"].shape != [len(seq_lengths)]:
        raise ValueError("numAcceptedTokens shape must be (B,)")
    if len(accepted_tokens) != len(seq_lengths) or any(
        value < 1 or value > seq_lengths[index]
        for index, value in enumerate(accepted_tokens)
    ):
        raise ValueError("numAcceptedTokens values must be in [1, Li]")
    if _tensor_is_missing(inputs["g"]) and _tensor_is_missing(inputs["gk"]):
        raise ValueError("at least one of g and gk must be provided")
    for name, expected_shape in (
        ("g", [total_tokens, value_heads]),
        ("gk", [total_tokens, value_heads, key_dim]),
    ):
        if not _tensor_is_missing(inputs[name]):
            if str(inputs[name].dtype).lower() != "fp32":
                raise ValueError(f"{name} dtype must be fp32")
            if inputs[name].shape != expected_shape:
                raise ValueError(f"invalid {name} shape")


def _generalize_case(case_config):
    inputs = _generalized_inputs(case_config)
    total_tokens, requested_key_heads, _ = map(int, inputs["query"].shape)
    max_state_heads = min(
        MAX_HEADS,
        MAX_STATE_ELEMENTS // (total_tokens * DIM_REQUIRED * DIM_REQUIRED),
    )
    key_heads = min(requested_key_heads, max_state_heads)
    requested_value_heads = int(inputs["value"].shape[1])
    value_heads = _select_value_heads(
        key_heads, requested_value_heads, max_state_heads
    )

    inputs["query"].shape = [total_tokens, key_heads, DIM_REQUIRED]
    inputs["key"].shape = [total_tokens, key_heads, DIM_REQUIRED]
    inputs["value"].shape = [total_tokens, value_heads, DIM_REQUIRED]
    requested_block_num = max(total_tokens, int(inputs["state"].shape[0]))
    max_block_num = MAX_STATE_ELEMENTS // (
        value_heads * DIM_REQUIRED * DIM_REQUIRED
    )
    block_num = min(requested_block_num, max_block_num)
    inputs["state"].shape = [
        block_num,
        value_heads,
        DIM_REQUIRED,
        DIM_REQUIRED,
    ]
    inputs["beta"].shape = [total_tokens, value_heads]
    inputs["scale"].range_values = 1.0 / math.sqrt(DIM_REQUIRED)

    actual_seq_lengths = _generalized_seq_lengths(
        total_tokens, int(inputs["actual_seq_lengths"].shape[0])
    )
    inputs["actual_seq_lengths"].dtype = "int32_fixed"
    inputs["actual_seq_lengths"].shape = [len(actual_seq_lengths)]
    inputs["actual_seq_lengths"].range_values = actual_seq_lengths

    state_indices = list(range(total_tokens))
    random.shuffle(state_indices)
    inputs["ssm_state_indices"].dtype = "int32_fixed"
    inputs["ssm_state_indices"].shape = [total_tokens]
    inputs["ssm_state_indices"].range_values = state_indices

    accepted_tokens = [
        random.randint(1, seq_length) for seq_length in actual_seq_lengths[1:]
    ]
    inputs["num_accepted_tokens"].dtype = "int32_fixed"
    inputs["num_accepted_tokens"].shape = [len(accepted_tokens)]
    inputs["num_accepted_tokens"].range_values = accepted_tokens

    inputs["g"].shape = [total_tokens, value_heads]
    inputs["gk"].shape = [total_tokens, value_heads, DIM_REQUIRED]
    if _tensor_is_missing(inputs["g"]) and _tensor_is_missing(inputs["gk"]):
        inputs["g"].range_values = [-0.02, -0.001]
    _validate_generalized_case(inputs)
    return case_config


@GENERATOR_REGISTRY.register("generator_recurrent_gated_delta_rule")
class RecurrentGatedDeltaRuleGenerator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)

    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        return _generalize_case(case_config)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize the recurrent_gated_delta_rule ATK matrix."
    )
    parser.add_argument(
        "--output",
        type=Path,
    )
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--smoke-arch", choices=("arch22", "arch35"),
                        help="Generate the CI groups for the selected architecture.")
    args = parser.parse_args()
    if args.smoke_arch and args.output is None:
        parser.error("--smoke-arch requires --output")
    output = args.output or Path(__file__).with_name(f"atk_{OP_NAME}.json")
    if args.smoke_arch:
        # Both upstream variants register the same ATK plugin name. Run the marker-input
        # generator in its own interpreter so both standalone CLI and ATK installs work.
        script = Path(__file__).with_name("arch35") / Path(__file__).name
        subprocess.run([sys.executable, str(script), "--smoke-arch", args.smoke_arch,
                        "--output", str(output)], check=True)
        return

    specs = build_specs()
    payloads = [
        _case_payload(case_id, spec) for case_id, spec in enumerate(specs)
    ]
    output.write_text(
        json.dumps(payloads, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.summary:
        print(f"total={len(payloads)} ids=0-{len(payloads) - 1}")
        for payload, spec in zip(payloads, specs):
            print(
                f"case_id={payload['id']} design_id={spec['design_id']} "
                f"name={spec['name']} "
                f"shape=T{spec['T']}-HK{spec['HK']}-HV{spec['HV']}-"
                f"K{spec['K']}-V{spec['V']} "
                f"state={spec['state_dtype']}/{spec['state_layout']} "
                f"input={spec['input_layout']} gate={spec['gate_mode']}"
            )


if __name__ == "__main__":
    main()