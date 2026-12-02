"""Generate the reviewed recurrent_gated_delta_rule ATK case matrix.

The committed accuracy matrix is frozen by detailed-design ID:
  * 0-99: RGDR-P001 through RGDR-P100
  * 100-199: RGDR-G001 through RGDR-G100
  * 200-222: RGDR-V001 through RGDR-V023 (A5 V2)

All positive cases use dimensions aligned to the 32B BF16 transfer block;
unaligned dimensions are invalid and are covered by op_host interception tests.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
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
ARCH22_STANDARD = {"acc": "mixed_tolerance_bm", "perf": "not_key"}

STATE_LAYOUTS = {
    "contiguous",
    "noncontiguous",
    "head_padded",
    "block_padded",
    "head_block_padded",
}
INPUT_LAYOUTS = {
    "contiguous",
    "noncontiguous_qkv",
    "noncontiguous_qkv_beta_g",
    "noncontiguous_metadata",
    "noncontiguous_qk",
    "noncontiguous_v_beta_g",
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
        "gate_mode": "g",
        "state_dtype": "fp32",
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

    # P001-P006: gate and state dtype.
    add("minimal_g_bf16_state", seq_lengths=[1], gate_mode="g", state_dtype="bf16")
    add("minimal_g_fp32_state", seq_lengths=[1], gate_mode="g", design_routes="P+A+D")
    add("two_token_g", gate_mode="g", state_dtype="bf16")
    add("two_token_g_variant", gate_mode="g", state_dtype="bf16")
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
        (16, 256, "heads_16_256", "P+A"),
        (256, 256, "heads_256_256", "P+A"),
    ]
    for key_heads, value_heads, name, routes in head_shapes:
        add(name, HK=key_heads, HV=value_heads, design_routes=routes, data_profile="traceable_gva")

    # P040-P055: state layout and state-index mapping.
    add("state_bf16_contiguous", gate_mode="g", state_dtype="bf16")
    add("state_fp32_contiguous", gate_mode="g")
    add("state_unused_blocks", gate_mode="g", block_num=6, state_indices=[0, 1])
    add("state_sparse_indices", seq_lengths=[3], gate_mode="g", block_num=6, state_indices=[1, 3, 5])
    add("state_head_padding", HK=2, HV=4, state_layout="head_padded", design_routes="P+A+D+F")
    add("state_block_padding", seq_lengths=[2, 1], HK=1, HV=2, state_layout="block_padded", design_routes="P+A+D+F")
    add("state_head_block_padding", seq_lengths=[2, 1], HK=2, HV=4, state_layout="head_block_padded", design_routes="P+A+D+F")
    add("state_noncontiguous_fp32", HK=2, HV=4, state_layout="noncontiguous", design_routes="P+A+D+F")
    add("state_indices_reversed", seq_lengths=[3], state_indices=[2, 1, 0])
    add("state_indices_permuted_per_sequence", seq_lengths=[2, 2], state_indices=[1, 0, 3, 2], HK=1, HV=2)
    add("accepted_sparse_state_index", seq_lengths=[3], accepted_tokens=[2], block_num=6, state_indices=[1, 3, 5])
    add("disjoint_sequence_state_blocks", seq_lengths=[2, 2], block_num=6, state_indices=[0, 1, 4, 5], HK=1, HV=2)
    add("state_index_rotation", seq_lengths=[3], block_num=3, state_indices=[1, 2, 0])
    add("zero_length_without_state_read", seq_lengths=[2, 0, 1], HK=1, HV=2)
    add("functional_contiguous_state", HK=2, HV=4, design_routes="D+F")
    add("functional_padded_state", HK=2, HV=4, state_layout="head_block_padded", design_routes="D+F")

    # P056-P070: platform, route and regression representatives. ATK executes
    # the stable Python route; design_routes records the originating matrix row.
    add("a2_baseline_matrix", seq_lengths=[8], state_dtype="bf16", platform_focus="ascend910b", design_routes="P")
    add("a3_baseline_matrix", seq_lengths=[3, 2, 1], accepted_tokens=[2, 1, 1], HK=2, HV=4, gate_mode="g", platform_focus="ascend910_93", design_routes="P")
    add("aclnn_example_shape", seq_lengths=[2], HK=2, HV=4, design_routes="A")
    add("mutable_baseline_shape", seq_lengths=[2], HK=2, HV=4, design_routes="D")
    add("functional_baseline_shape", seq_lengths=[2], HK=2, HV=4, state_layout="head_padded", design_routes="F")
    add("four_route_g_bf16_shape", gate_mode="g", state_dtype="bf16", design_routes="P+A+D+F")
    add("four_route_g_fp32_shape_variant", gate_mode="g", design_routes="P+A+D+F")
    add("four_route_both_gva3_varlen", seq_lengths=[2, 1], HK=2, HV=6, design_routes="P+A+D+F")
    add("four_route_accepted_prefix_gva2", prefix_tokens=1, seq_lengths=[2, 3], accepted_tokens=[1, 3], HK=2, HV=4, design_routes="P+A+D+F")
    add("noncontiguous_qkv_beta_g", HK=2, HV=4, gate_mode="g", input_layout="noncontiguous_qkv_beta_g", design_routes="P")
    add("noncontiguous_metadata", seq_lengths=[2, 1], HK=2, HV=4, input_layout="noncontiguous_metadata", design_routes="P")
    add("nondefault_stream_shape", HK=32, HV=96, platform_focus="all", design_routes="P", stream_mode="nondefault")
    add("reuse_state_two_calls", HK=2, HV=4, repeat_calls=2, design_routes="P")
    add("independent_stream_state_shape", seq_lengths=[2, 1], HK=2, HV=4, design_routes="P", stream_mode="independent")
    add("accepted_tokens_gqa_regression", seq_lengths=[3, 2, 1], accepted_tokens=[2, 1, 1], HK=2, HV=4, gate_mode="g", design_routes="P+A+D+F")

    # P071-P082: gate, state layout and input layout cross coverage.
    add("bf16_state_head_padding_g", HK=2, HV=4, gate_mode="g", state_dtype="bf16", state_layout="head_padded")
    add("bf16_state_block_padding_g_variant", seq_lengths=[2, 1], HK=2, HV=4, gate_mode="g", state_dtype="bf16", state_layout="block_padded")
    add("bf16_state_head_block_padding_both", HK=2, HV=6, state_dtype="bf16", state_layout="head_block_padded")
    add("bf16_state_noncontiguous_both", HK=2, HV=8, state_dtype="bf16", state_layout="noncontiguous")
    add("fp32_state_head_padding_g_variant", HK=2, HV=6, gate_mode="g", state_layout="head_padded")
    add("fp32_state_block_padding_both", seq_lengths=[2, 1], HK=2, HV=8, state_layout="block_padded")
    add("fp32_state_noncontiguous_g", HK=4, HV=8, gate_mode="g", state_layout="noncontiguous")
    add("noncontiguous_qk_g", HK=2, HV=4, gate_mode="g", input_layout="noncontiguous_qk")
    add("noncontiguous_v_beta_g", HK=2, HV=6, gate_mode="g", input_layout="noncontiguous_v_beta_g")
    add("noncontiguous_all_both", seq_lengths=[2, 1], HK=2, HV=8, input_layout="noncontiguous_all")
    add("head_padding_noncontiguous_qkv", HK=2, HV=4, state_layout="head_padded", input_layout="noncontiguous_qkv_beta_g")
    add("accepted_noncontiguous_metadata", seq_lengths=[3], accepted_tokens=[2], HK=2, HV=6, gate_mode="g", input_layout="noncontiguous_metadata")

    # P083-P091: longer metadata chains, index permutations and scale values.
    add("sixteen_single_token_sequences", seq_lengths=[1] * 16, HK=2, HV=4, gate_mode="g")
    add("alternating_zero_length_sequences", seq_lengths=[1, 0] * 8, HK=2, HV=4, gate_mode="g")
    add("long_prefix_max_mtp", prefix_tokens=8, seq_lengths=[8], HK=2, HV=4)
    add("eight_max_mtp_sequences", seq_lengths=[8] * 8, HK=1, HV=2, state_dtype="bf16")
    add("increasing_lengths_and_accepted", seq_lengths=list(range(1, 9)), accepted_tokens=list(range(1, 9)), HK=2, HV=4)
    add("disjoint_state_across_batches", seq_lengths=[1] * 8, block_num=8, state_indices=[7, 0, 6, 1, 5, 2, 4, 3], HK=2, HV=4, gate_mode="g")
    add("prefix_accepted_sparse_indices", prefix_tokens=4, seq_lengths=[2, 3], accepted_tokens=[1, 3], block_num=10,
        state_indices=[8, 7, 6, 5, 0, 2, 4, 1, 3], HK=2, HV=4)
    add("unit_scale", seq_lengths=[4], HK=2, HV=4, scale=1.0, gate_mode="g")
    add("small_scale", seq_lengths=[4], HK=2, HV=4, scale=0.03125, gate_mode="g")

    # P092-P096: additional divisible head mappings.
    add("heads_5_10", HK=5, HV=10, data_profile="traceable_gva")
    add("heads_7_21", HK=7, HV=21, data_profile="traceable_gva")
    add("heads_12_48", HK=12, HV=48, data_profile="traceable_gva")
    add("heads_25_100", HK=25, HV=100, data_profile="traceable_gva")
    add("heads_128_256", seq_lengths=[1], HK=128, HV=256, state_dtype="bf16", data_profile="traceable_gva")

    # P097-P100: repeated calls and numerical profiles.
    add("repeat_two_calls_bf16_state", HK=2, HV=4, state_dtype="bf16", repeat_calls=2)
    add("repeat_three_calls_fp32_state", seq_lengths=[1], HK=2, HV=4, gate_mode="g", repeat_calls=3)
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
        (5, 80, "gva_5_80", "ascend950", "P+A"),
        (16, 256, "gva_16_256", "all", "P+A"),
        (256, 256, "gva_256_256", "all", "P+A+D"),
    ]
    for key_heads, value_heads, name, platform, routes in mappings:
        add(name, HK=key_heads, HV=value_heads, platform_focus=platform, design_routes=routes)

    # G017-G032: gate and state dtype.
    add("gva_g_bf16_state", HK=2, HV=8, gate_mode="g", state_dtype="bf16")
    add("gva_g_fp32_state", HK=2, HV=8, gate_mode="g")
    add("gva_g_bf16_state_variant", HK=2, HV=8, gate_mode="g", state_dtype="bf16")
    add("gva_g_fp32_state_variant", HK=2, HV=8, gate_mode="g")
    add("gva_both_bf16_state", HK=2, HV=8, state_dtype="bf16")
    add("gva_both_fp32_state", HK=2, HV=8)
    add("gva_per_head_g", HK=2, HV=6, gate_mode="g", gate_profile="per_head")
    add("gva_g_column_profile", HK=2, HV=6, gate_mode="g", gate_profile="column_pulse")
    add("gva_near_zero_g", HK=32, HV=96, gate_mode="g", gate_profile="near_zero", platform_focus="ascend950")
    add("gva_strong_decay_g", HK=32, HV=96, gate_mode="g", gate_profile="strong_decay", platform_focus="ascend950")
    add("gva_near_zero_g_variant", HK=24, HV=96, gate_mode="g", gate_profile="near_zero", platform_focus="ascend950")
    add("gva_strong_decay_g_variant", HK=24, HV=96, gate_mode="g", gate_profile="strong_decay", platform_focus="ascend950")
    add("gva_per_head_beta", HK=1, HV=8, beta_profile="per_head")
    add("gva_state_pulse_hv2", HK=2, HV=6, state_profile="pulse_hv2")
    add("gva_state_pulse_hv3", HK=2, HV=6, state_profile="pulse_hv3")
    add("gva_bf16_fp32_state_pair", HK=48, HV=96, state_profile="traceable")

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
    add("gva_disjoint_sparse_blocks", seq_lengths=[2, 2], block_num=10, state_indices=[1, 3, 6, 8], HK=2, HV=8)
    add("gva_complex_metadata", prefix_tokens=1, seq_lengths=[2, 3], accepted_tokens=[1, 3], HK=24, HV=96, design_routes="P+A+D+F")

    # G049: aligned key/value dimensions and UB slicing at the supported 128 dimension.
    gva_dimensions = [
        (128, 128, 32, 96, "gva_dims_128_128", "all"),
    ]
    for key_dim, value_dim, key_heads, value_heads, name, platform in gva_dimensions:
        add(name, K=key_dim, V=value_dim, HK=key_heads, HV=value_heads, platform_focus=platform)

    # G050-G065: state layout, indices and route representatives.
    add("gva_state_bf16_contiguous", HK=2, HV=8, state_dtype="bf16")
    add("gva_state_fp32_contiguous", HK=2, HV=8)
    add("gva_state_head_padding_bf16", HK=2, HV=6, state_dtype="bf16", state_layout="head_padded", design_routes="P+A+D+F")
    add("gva_state_head_padding_fp32", HK=2, HV=6, state_layout="head_padded", design_routes="P+A+D+F")
    add("gva_state_block_padding", seq_lengths=[2, 1], HK=2, HV=8, state_layout="block_padded", design_routes="P+A+D+F")
    add("gva_state_head_block_padding", HK=32, HV=96, state_layout="head_block_padded", design_routes="P+A+D+F")
    add("gva_sparse_state_indices", block_num=4, state_indices=[1, 3], HK=2, HV=8)
    add("gva_reversed_state_indices", state_indices=[1, 0], HK=2, HV=6)
    add("gva_state_index_rotation", block_num=2, state_indices=[1, 0], HK=2, HV=8)
    add("gva_accepted_permuted_index", seq_lengths=[3], accepted_tokens=[2], state_indices=[2, 0, 1], HK=2, HV=6)
    add("gva_three_route_shape", HK=2, HV=8, design_routes="P+A+D")
    add("gva_mutable_functional_shape", HK=2, HV=6, state_layout="head_padded", design_routes="D+F")
    add("gva_noncontiguous_qk", HK=2, HV=8, input_layout="noncontiguous_qk", design_routes="P")
    add("gva_noncontiguous_v_beta_g", HK=2, HV=8, input_layout="noncontiguous_v_beta_g", design_routes="P")
    add("gva_nondefault_stream_shape", HK=32, HV=96, stream_mode="nondefault", design_routes="P")
    add("gva_all_complex_views", HK=24, HV=96, state_layout="head_block_padded", input_layout="noncontiguous_all", design_routes="P+A+D+F")

    # G066-G075: additional GVA ratios and upper head-count boundaries.
    add("gva_5_10", HK=5, HV=10, gate_mode="g")
    add("gva_7_14", HK=7, HV=14, gate_mode="g")
    add("gva_10_20", HK=10, HV=20)
    add("gva_12_36", HK=12, HV=36)
    add("gva_16_48", HK=16, HV=48, gate_mode="g")
    add("gva_25_100", HK=25, HV=100, gate_mode="g")
    add("gva_32_128", HK=32, HV=128)
    add("gva_64_256", seq_lengths=[1], HK=64, HV=256, state_dtype="bf16")
    add("gva_128_256", seq_lengths=[1], HK=128, HV=256, gate_mode="g", state_dtype="bf16")
    add("gva_15_240", seq_lengths=[1], HK=15, HV=240, gate_mode="g", state_dtype="bf16")

    # G076-G083: gate, state dtype and numerical-profile cross coverage.
    add("gva_g_bf16_head_padding", HK=4, HV=12, gate_mode="g", state_dtype="bf16", state_layout="head_padded")
    add("gva_g_fp32_block_padding", seq_lengths=[2, 1], HK=4, HV=12, gate_mode="g", state_layout="block_padded")
    add("gva_g_bf16_head_block_padding_variant", HK=6, HV=18, gate_mode="g", state_dtype="bf16", state_layout="head_block_padded")
    add("gva_g_fp32_noncontiguous_state_variant", HK=6, HV=18, gate_mode="g", state_layout="noncontiguous")
    add("gva_both_bf16_near_zero", HK=8, HV=24, state_dtype="bf16", gate_profile="near_zero")
    add("gva_both_fp32_strong_decay", HK=8, HV=24, gate_profile="strong_decay")
    add("gva_per_head_gate_and_beta", HK=4, HV=12, gate_mode="g", gate_profile="per_head", beta_profile="per_head")
    add("gva_g_profile_traceable_state", HK=6, HV=18, gate_mode="g", gate_profile="column_pulse", state_profile="traceable")

    # G084-G091: long varlen, accepted-token and state-index chains.
    add("gva_sixteen_single_token_sequences", seq_lengths=[1] * 16, HK=4, HV=12)
    add("gva_alternating_zero_length_sequences", seq_lengths=[1, 0] * 8, HK=4, HV=12)
    add("gva_long_prefix_max_mtp", prefix_tokens=8, seq_lengths=[8], HK=4, HV=12)
    add("gva_increasing_lengths_accepted", seq_lengths=list(range(1, 9)), accepted_tokens=list(range(1, 9)), HK=4, HV=12)
    add("gva_eight_max_mtp_accepted", seq_lengths=[8] * 8, accepted_tokens=list(range(1, 9)), HK=2, HV=8, state_dtype="bf16")
    add("gva_interleaved_state_indices", seq_lengths=[2] * 4, block_num=8,
        state_indices=[0, 2, 4, 6, 1, 3, 5, 7], HK=4, HV=12)
    add("gva_sparse_state_chain", seq_lengths=[4, 3, 2, 1], block_num=12, state_indices=[9, 0, 8, 1, 7, 2, 6, 3, 5, 4], HK=4, HV=12)
    add("gva_prefix_accepted_complex_chain", prefix_tokens=4, seq_lengths=[4, 3, 2, 1], accepted_tokens=[2, 3, 1, 1], HK=24, HV=96)

    # G092-G099: combined state and input views plus repeat calls.
    add("gva_bf16_head_padding_noncontiguous_qk", HK=4, HV=12, state_dtype="bf16", state_layout="head_padded", input_layout="noncontiguous_qk")
    add("gva_fp32_block_padding_noncontiguous_v", HK=4, HV=12, state_layout="block_padded", input_layout="noncontiguous_v_beta_g")
    add("gva_bf16_head_block_noncontiguous_all", HK=4, HV=12, state_dtype="bf16", state_layout="head_block_padded", input_layout="noncontiguous_all")
    add("gva_fp32_noncontiguous_state_and_qkv", HK=4, HV=12, state_layout="noncontiguous", input_layout="noncontiguous_qkv_beta_g")
    add("gva_accepted_noncontiguous_metadata", seq_lengths=[3], accepted_tokens=[2], HK=4, HV=12, gate_mode="g", input_layout="noncontiguous_metadata")
    add("gva_head_padding_repeat_two", HK=4, HV=12, state_layout="head_padded", repeat_calls=2)
    add("gva_block_padding_repeat_three", seq_lengths=[1], HK=4, HV=12, state_layout="block_padded", repeat_calls=3)
    add("gva_large_complex_views", HK=16, HV=48, state_layout="head_block_padded", input_layout="noncontiguous_all")

    # G100: combined regression representative.
    add("gva_full_regression_chain", prefix_tokens=1, seq_lengths=[8, 4, 2, 1], accepted_tokens=[5, 3, 1, 1], HK=8, HV=24, state_dtype="bf16", state_layout="head_block_padded", input_layout="noncontiguous_all", design_routes="P+A+D+F")

    if len(profiles) != 100:
        raise AssertionError(f"expected 100 G profiles, got {len(profiles)}")
    return profiles


def _build_v2_profiles() -> list[dict]:
    profiles: list[dict] = []

    def add(name: str, **overrides) -> None:
        profile = _profile(name, **overrides)
        profile["design_id"] = f"RGDR-V{len(profiles) + 1:03d}"
        profile["tags"] = "accuracy,generalization,v2,positive"
        profile["platform_focus"] = "ascend950"
        profile["soc"] = "ascend950"
        profiles.append(profile)

    # Three fixed seeds for each major V2 branch family.
    add("v2_no_gate_fp32_state", gate_mode="none", seq_lengths=[4])
    add("v2_no_gate_bf16_state", gate_mode="none", seq_lengths=[3], state_dtype="bf16")
    add("v2_no_gate_prefix_zero_length", gate_mode="none", prefix_tokens=2,
        seq_lengths=[0, 2], HK=2, HV=4)

    add("v2_qk_norm_beta_sigmoid", gate_mode="none", seq_lengths=[4],
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
    add("v2_beta_sigmoid_allow_negative", gate_mode="none", seq_lengths=[3],
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, beta_dtype="fp32")
    add("v2_qk_norm_bf16_state_gva", gate_mode="none", seq_lengths=[2, 1],
        HK=2, HV=4, state_dtype="bf16", use_qk_l2norm_in_kernel=True)

    add("v2_raw_gate_with_bias", gate_mode="g", seq_lengths=[4],
        use_gate_in_kernel=True, with_dt_bias=True)
    add("v2_raw_gate_without_bias", gate_mode="g", seq_lengths=[3],
        use_gate_in_kernel=True, with_dt_bias=False)
    add("v2_raw_bf16_gate_gva", gate_mode="g", seq_lengths=[2], HK=2, HV=4,
        g_dtype="bf16", use_gate_in_kernel=True, with_dt_bias=True)

    add("v2_rank2_indices_single", gate_mode="none", seq_lengths=[4],
        ssm_state_indices_rank=2, state_index_width=4,
        state_indices=[[0, 1, 2, 3]])
    add("v2_rank2_indices_varlen", gate_mode="none", seq_lengths=[3, 2], HK=2, HV=4,
        ssm_state_indices_rank=2, state_index_width=3,
        state_indices=[[0, 1, 2], [3, 4, 5]])
    add("v2_rank2_indices_accepted", gate_mode="none", seq_lengths=[3, 2],
        accepted_tokens=[2, 1], ssm_state_indices_rank=2, state_index_width=3,
        state_indices=[[5, 0, 4], [2, 1, 3]])

    add("v2_noncontiguous_qkv", gate_mode="none", seq_lengths=[4],
        input_layout="noncontiguous_qkv")
    add("v2_noncontiguous_state", gate_mode="none", seq_lengths=[3], HK=2, HV=4,
        state_layout="noncontiguous")
    add("v2_strided_qkv_padded_state_bf16", gate_mode="none", seq_lengths=[2, 1],
        HK=2, HV=4, state_dtype="bf16", state_layout="head_block_padded",
        input_layout="noncontiguous_qkv")

    # V016-V023: every (State, g, beta) dtype TilingKey instance.
    for state_dtype in ("bf16", "fp32"):
        for g_dtype in ("bf16", "fp32"):
            for beta_dtype in ("bf16", "fp32"):
                add(
                    f"v2_tiling_key_{state_dtype}_{g_dtype}_{beta_dtype}",
                    gate_mode="g",
                    seq_lengths=[2],
                    state_dtype=state_dtype,
                    g_dtype=g_dtype,
                    beta_dtype=beta_dtype,
                )

    return profiles


def _finalize(profile: dict, case_id: int) -> dict:
    spec = deepcopy(profile)
    # P/G IDs are retained for traceability, but V2 has no Gk mode.
    spec["gate_mode"] = "none" if spec.get("gate_mode") == "none" else "g"
    prefix_tokens = int(spec.get("prefix_tokens", 0))
    seq_lengths = [int(value) for value in spec["seq_lengths"]]
    total_tokens = prefix_tokens + sum(seq_lengths)
    index_rank = int(spec.get("ssm_state_indices_rank", 1))
    if index_rank == 2:
        state_width = int(spec.get("state_index_width", max(seq_lengths, default=1)))
        raw_indices = spec.get("state_indices", range(len(seq_lengths) * state_width))
        if isinstance(raw_indices, list) and raw_indices and isinstance(raw_indices[0], list):
            state_indices = [[int(value) for value in row] for row in raw_indices]
        else:
            flat_indices = [int(value) for value in raw_indices]
            state_indices = [
                flat_indices[row * state_width:(row + 1) * state_width]
                for row in range(len(seq_lengths))
            ]
        flattened_indices = [value for row in state_indices for value in row]
    else:
        state_indices = [int(value) for value in spec.get("state_indices", range(total_tokens))]
        flattened_indices = state_indices
    minimum_blocks = max(flattened_indices, default=0) + 1
    spec.update(
        {
            "op": OP_NAME,
            "case_id": case_id,
            "seed": SEED_BASE + case_id,
            "route": "ascendc",
            "soc": str(spec.get("soc", "all")),
            "dtype": "bf16",
            "B": len(seq_lengths),
            "T": total_tokens,
            "block_num": int(spec.get("block_num", max(total_tokens, minimum_blocks))),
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
    v2_count = sum(str(spec["design_id"]).startswith("RGDR-V") for spec in specs)
    expected_ids += [f"RGDR-G{index:03d}" for index in range(1, gva_count + 1)]
    expected_ids += [f"RGDR-V{index:03d}" for index in range(1, v2_count + 1)]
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
        if int(spec.get("prefix_tokens", 0)) < 0:
            raise ValueError(f"{spec['design_id']}: prefix_tokens must be non-negative")
        if int(spec["T"]) <= 0:
            raise ValueError(f"{spec['design_id']}: T must be positive")
        if not (1 <= int(spec["HK"]) <= int(spec["HV"]) <= 256):
            raise ValueError(f"{spec['design_id']}: invalid HK/HV range")
        if int(spec["HV"]) % int(spec["HK"]) != 0:
            raise ValueError(f"{spec['design_id']}: HV must be divisible by HK")
        if int(spec["HV"]) // int(spec["HK"]) > 16:
            raise ValueError(f"{spec['design_id']}: HV/HK must be in [1,16]")
        if int(spec["K"]) != DIM_REQUIRED or int(spec["V"]) != DIM_REQUIRED:
            raise ValueError(f"{spec['design_id']}: K/V must equal {DIM_REQUIRED}")
        if spec["gate_mode"] not in {"none", "g"}:
            raise ValueError(f"{spec['design_id']}: invalid gate_mode")
        if spec.get("g_dtype", "fp32") not in {"bf16", "fp32"}:
            raise ValueError(f"{spec['design_id']}: invalid g_dtype")
        if spec.get("beta_dtype", "bf16") not in {"bf16", "fp32"}:
            raise ValueError(f"{spec['design_id']}: invalid beta_dtype")
        if spec["state_dtype"] not in {"bf16", "fp32"}:
            raise ValueError(f"{spec['design_id']}: invalid state_dtype")
        if spec["state_layout"] not in STATE_LAYOUTS:
            raise ValueError(f"{spec['design_id']}: invalid state_layout")
        if spec["input_layout"] not in INPUT_LAYOUTS:
            raise ValueError(f"{spec['design_id']}: invalid input_layout")
        if int(spec.get("ssm_state_indices_rank", 1)) == 2:
            state_width = int(spec.get("state_index_width", 0))
            rows = spec["state_indices"]
            if len(rows) != len(seq_lengths) or state_width <= 0 or any(
                len(row) != state_width for row in rows
            ):
                raise ValueError(f"{spec['design_id']}: rank-2 state_indices must be [B, W]")
            if any(length > state_width for length in seq_lengths):
                raise ValueError(f"{spec['design_id']}: rank-2 state width must cover each sequence")
            state_indices = [int(value) for row in rows for value in row]
        else:
            state_indices = [int(value) for value in spec["state_indices"]]
            if len(state_indices) != int(spec["T"]):
                raise ValueError(f"{spec['design_id']}: state_indices length must equal T")
        if any(value < 0 or value >= int(spec["block_num"]) for value in state_indices):
            raise ValueError(f"{spec['design_id']}: state index out of range")
        if len(set(state_indices)) != len(state_indices):
            raise ValueError(f"{spec['design_id']}: state indices must be unique")
        accepted = spec.get("accepted_tokens")
        if accepted is not None:
            accepted = [int(value) for value in accepted]
            if len(accepted) != len(seq_lengths):
                raise ValueError(f"{spec['design_id']}: accepted_tokens length must equal B")
            if any(value < 1 or value > seq_lengths[index] for index, value in enumerate(accepted)):
                raise ValueError(f"{spec['design_id']}: accepted token out of range")


def build_specs() -> list[dict]:
    profiles = _build_positive_profiles() + _build_gva_profiles() + _build_v2_profiles()
    specs = [_finalize(profile, case_id) for case_id, profile in enumerate(profiles)]
    _validate_specs(specs)
    return specs


def _spec(index: int) -> dict:
    specs = build_specs()
    return deepcopy(specs[index % len(specs)])


def _input(name: str, dtype: str, value, *, input_type: str = "attr", shape=None):
    return {
        "name": name,
        "type": input_type,
        "required": True,
        "dtype": dtype,
        "shape": shape,
        "range_values": value,
        "backward": False,
    }


def _case_payload(case_id: int, spec: dict) -> dict:
    inputs = [
        _input("low_precision_marker", "bf16", [0, 0], input_type="tensor", shape=[1]),
        _input("fp32_marker", "fp32", [0, 0], input_type="tensor", shape=[1]),
        _input(
            "case_spec",
            "string",
            json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        ),
        _input("design_id", "string", spec["design_id"]),
        _input("dtype", "string", spec["dtype"]),
        _input("state_dtype", "string", spec["state_dtype"]),
        _input("state_layout", "string", spec["state_layout"]),
        _input("input_layout", "string", spec["input_layout"]),
        _input("B", "int", spec["B"]),
        _input("T", "int", spec["T"]),
        _input("HK", "int", spec["HK"]),
        _input("HV", "int", spec["HV"]),
        _input("K", "int", spec["K"]),
        _input("V", "int", spec["V"]),
        _input("block_num", "int", spec["block_num"]),
        _input("gate_mode", "string", spec["gate_mode"]),
        _input("use_accepted_tokens", "bool", "accepted_tokens" in spec),
        _input("prefix_tokens", "int", int(spec.get("prefix_tokens", 0))),
        _input("case_id", "int", case_id),
        _input("seed", "int", spec["seed"]),
        _input("soc", "string", spec["soc"]),
        _input("route", "string", spec["route"]),
    ]
    return {
        "id": case_id,
        "default_seed": spec["seed"],
        "name": OP_NAME,
        "aclnn_name": "RecurrentGatedDeltaRule",
        "version": "v2.1",
        "api": "pytorch",
        "api_type": f"executor_{OP_NAME}",
        "expected_error_msg": None,
        "backward": False,
        "standard": ARCH22_STANDARD if spec.get("arch22") else STANDARD,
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


@GENERATOR_REGISTRY.register("generator_recurrent_gated_delta_rule")
class RecurrentGatedDeltaRuleGenerator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)

    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        del case_config
        index = max(int(self.index) - 1, 0)
        spec = _spec(index)
        payload = _case_payload(index % len(build_specs()), spec)
        return CaseConfig(**payload)


# Historical CI extends the reviewed designs by scale and keeps their source seeds.
_SMOKE_SCALES = (0.0625, 0.125, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0)
_SMOKE_EXCLUDED = {
    "arch22": {28, 30, 67, 106, 108, 145, 165, 184, 186, 191},
    "arch35": {6, 18, 30, 42, 54, 66, 78, 90},
}
# IDs and provenance can differ between two designs with the same operator parameters.
_DESIGN_METADATA = {
    "name", "case_id", "seed", "design_id", "design_routes", "platform_focus",
    "tags", "soc", "route",
}
_SMOKE_AXES = ("dtype", "state_v_first", "beta_dtype", "use_gate_in_kernel",
               "use_qk_l2norm_in_kernel", "gate_mode", "allow_neg_eigval", "state_dtype")


def _arch22_smoke_profiles(base):
    flags = ("use_qk_l2norm_in_kernel", "use_gate_in_kernel",
             "use_beta_sigmoid_in_kernel", "allow_neg_eigval")
    combinations = [v for v in itertools.product((False, True), repeat=4) if not v[3] or v[2]]
    profiles = deepcopy(base[:200])
    for i, spec in enumerate(profiles):
        spec.update(arch22=True, design_id=f"RGDR-A{i+1:03}", name=f"arch22_{i:03}",
                    platform_focus="ascend910b,ascend910_93", gate_mode="g",
                    beta_dtype="fp32" if i // 2 % 2 else "bf16",
                    g_dtype="bf16" if i // 4 % 2 else "fp32",
                    state_dtype="fp32" if i % 2 else "bf16")
        spec["HK"] = max(spec["HK"], spec["HV"] // 16)
        spec.update(zip(flags, combinations[i // 8 % len(combinations)]))
        if i % 17 == 0 and not spec["use_gate_in_kernel"]:
            spec["gate_mode"] = "none"
        if i >= 192:
            lengths = ([9], [16], [17], [9, 0, 17])[(i - 192) % 4]
            tokens = spec.get("prefix_tokens", 0) + sum(lengths)
            spec.update(seq_lengths=lengths, B=len(lengths), T=tokens,
                        block_num=tokens, state_indices=list(range(tokens)))
            spec.pop("accepted_tokens", None)
    return profiles


def _smoke_parameters(spec):
    return json.dumps({k: v for k, v in spec.items() if k not in _DESIGN_METADATA},
                      sort_keys=True)


def _smoke_cases(arch):
    base = build_specs()
    arch22 = _arch22_smoke_profiles(base)
    seen = {_smoke_parameters(spec) for spec in base + arch22}
    buckets = {}
    for scale in _SMOKE_SCALES:
        for design in arch22 if arch == "arch22" else base:
            spec = dict(design, scale=scale)
            key = _smoke_parameters(spec)
            if key in seen:
                continue
            seen.add(key)
            axes = tuple(spec.get(k) for k in _SMOKE_AXES)
            buckets.setdefault(axes, []).append(spec)

    # Stable ascending tensor size within each mode, round robin across modes.
    for bucket in buckets.values():
        bucket.sort(key=lambda s: s["B"] * s["T"] * s["HV"] * max(128, s["K"]))
    rounds = itertools.zip_longest(*buckets.values())
    selected = itertools.islice((s for group in rounds for s in group if s is not None), 200)
    platform = {"arch22": "A2", "arch35": "A5"}[arch]
    rows = []
    for case_id, spec in enumerate(selected):
        if case_id in _SMOKE_EXCLUDED[arch]:
            continue
        row = _case_payload(spec["case_id"], spec)
        row.update(id=case_id, name=f"recurrent_coherent_{platform}_{case_id:03}",
                   api_type="fla_smoke", standard=STANDARD)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize the recurrent_gated_delta_rule ATK matrix."
    )
    parser.add_argument(
        "--output",
        type=Path,
    )
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--tiling-key-only", action="store_true")
    parser.add_argument("--smoke-arch", choices=("arch22", "arch35"),
                        help="Generate the grouped CI case manifest.")
    args = parser.parse_args()
    if args.smoke_arch and args.output is None:
        parser.error("--smoke-arch requires --output")
    output = args.output or Path(__file__).with_name(f"atk_{OP_NAME}.json")

    if args.smoke_arch:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from smoke_manifest import make_group, write_manifest

        platform = {"arch22": "A2", "arch35": "A5"}[args.smoke_arch]
        rows = _smoke_cases(args.smoke_arch)
        group = make_group(f"{OP_NAME}-{platform}-generated",
                           f"executor_{OP_NAME}.py", "fp32", rows)
        write_manifest(output, [group])
        return

    specs = build_specs()
    if args.tiling_key_only:
        specs = [spec for spec in specs if spec["design_id"] >= "RGDR-V016"]
    payloads = [
        _case_payload(int(spec["case_id"]), spec) for spec in specs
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
