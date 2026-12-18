#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import gc
import statistics
import time
from dataclasses import dataclass
from itertools import product

import pytest
import torch
import torch_npu  # noqa: F401

import ascend_ops  # noqa: F401; loads the C++ registrations

from fla_npu.ops import ascendc as baseline

chunk_kda_fwd = torch.ops.ascend_ops.chunk_kda_fwd

SEEDS = [20260812, 31415, 271828]


def composition_specs(seed):
    index = 0
    for gate in ("bf16", "fp32"):
        for beta in ("bf16", "fp32"):
            # The original Prepare tiler rejects safe_gate=True without kernel gate.
            for safe, in_kernel in [(False, False), (False, True), (True, True)]:
                for save in (False, True):
                    # Each Prepare dtype/gate/output key occurs once. Orthogonal
                    # bits cover the H dense/varlen, final-state and V-first keys.
                    packed = bool(index & 2)
                    yield dict(seed=seed, tokens=8192, hk=2, ratio=16, layout="BSND",
                               cu=list(range(0, 8193, 1024)) if packed else None,
                               gate_dtype=gate, beta_dtype=beta,
                               options=dict(safe_gate=safe, use_gate_in_kernel=in_kernel,
                                            disable_recompute=save, output_final_state=bool(index & 4),
                                            state_v_first=bool(index & 8), return_intermediate_states=save))
                    index += 1


def generalization_specs():
    """Cross head counts with fused/composition tails and packed layouts."""
    for hk, ratio, tokens, layout, gate, beta in product(
        (1, 3, 4, 8, 32), (1, 3, 7, 16), (65, 129),
        ("BSND", "BNSD"), ("bf16", "fp32"), ("bf16", "fp32")
    ):
        yield dict(hk=hk, ratio=ratio, tokens=tokens, layout=layout,
                   batch=1 if tokens == 65 else 2, gate_dtype=gate, beta_dtype=beta)
    shapes = [
        dict(hk=1, ratio=16, tokens=16385),
        dict(hk=3, ratio=3, tokens=32769),
        dict(hk=3, ratio=16, tokens=8193),
        dict(hk=3, ratio=16, tokens=8193, layout="TND", cu=(0, 1, 65, 8193)),
        dict(hk=3, ratio=16, tokens=8193, layout="NTD", cu=(0, 1, 65, 8193)),
    ]
    for shape, gate, beta, save in product(shapes, ("bf16", "fp32"), ("bf16", "fp32"), (False, True)):
        yield dict(shape, gate_dtype=gate, beta_dtype=beta,
                   options=dict(disable_recompute=save, return_intermediate_states=save))


def reference_result(call, *, verify_repeat=False):
    """Exclude unusable ACLNN baselines without relaxing direct comparisons."""
    try:
        result = call()
        torch.npu.synchronize()
    except RuntimeError as error:
        pytest.skip(f"ACLNN baseline failed: {error}")
    for index, value in enumerate(result):
        if isinstance(value, torch.Tensor) and not torch.isfinite(value).all().item():
            pytest.skip(f"ACLNN baseline output[{index}] is nonfinite")
    if verify_repeat:
        # Empty-sequence states may be unwritten by the existing baseline.
        # Prove a baseline repeatability failure before excluding such a case.
        repeated = reference_result(call)
        for index, (first, second) in enumerate(zip(result, repeated)):
            if isinstance(first, torch.Tensor) and not torch.equal(first, second):
                pytest.skip(f"ACLNN baseline output[{index}] differs between identical calls")
    return result


@dataclass(frozen=True)
class Case:
    batch: int = 1
    tokens: int = 128
    hk: int = 2
    ratio: int = 1
    layout: str = "BNSD"
    gate_dtype: torch.dtype = torch.float32
    beta_dtype: torch.dtype = torch.float32
    cu: tuple = None
    seed: int = 20260812
    profile: str = "small_normal"


def inputs(case):
    # Freeze one CPU sample, then transfer exactly the same values for both paths.
    generator = torch.Generator().manual_seed(case.seed)
    t, hk, hv = case.tokens, case.hk, case.hk * case.ratio

    def normal(shape, dtype=torch.bfloat16):
        if case.profile == "unit_uniform":
            value = torch.rand(shape, generator=generator) * 2 - 1
        else:
            std = 1.0 if case.profile == "unit_normal" else 0.08
            value = torch.randn(shape, generator=generator) * std
        return value.to(dtype).npu()

    q, k = [normal((case.batch, t, hk, 128)) for _ in range(2)]
    v = normal((case.batch, t, hv, 128))
    raw = torch.randn((case.batch, t, hv, 128), generator=generator).to(case.gate_dtype).npu()
    beta = torch.rand((case.batch, t, hv), generator=generator).to(case.beta_dtype).npu()
    a_log = torch.linspace(-6.0, -2.0, hv, device=q.device)
    bias = normal((hv * 128,), torch.float32)
    if case.layout in ("BNSD", "NTD"):
        q, k, v, raw = [x.transpose(1, 2).contiguous() for x in (q, k, v, raw)]
    if case.layout in ("TND", "NTD"):
        q, k, v, raw, beta = [x.squeeze(0) for x in (q, k, v, raw, beta)]
    return q, k, v, raw, beta, a_log, bias


def calls(case, **overrides):
    q, k, v, raw, beta, a_log, bias = inputs(case)
    beta_model = beta.transpose(1, 2).contiguous() if case.layout == "BNSD" else beta.transpose(0, 1).contiguous() if case.layout == "NTD" else beta
    kwargs = dict(cu_seqlens=case.cu, layout=case.layout, safe_gate=True,
                  use_gate_in_kernel=True, A_log=a_log, dt_bias=bias,
                  disable_recompute=True, output_final_state=True,
                  return_intermediate_states=True)
    kwargs.update(overrides)
    if not kwargs["use_gate_in_kernel"]:
        raw = -raw.abs() * 0.01
        kwargs.update(A_log=None, dt_bias=None)
    args = (q, k, v, raw, beta_model, 128 ** -0.5)
    return (lambda: baseline.npu_chunk_kda_fwd(*args, **kwargs),
            lambda: chunk_kda_fwd(*args, **kwargs))


def compare(reference, actual):
    assert len(reference) == len(actual)
    for index, (expected, observed) in enumerate(zip(reference, actual)):
        if expected is None or observed is None:
            assert expected is observed, f"output[{index}] optionality"
            continue
        assert expected.shape == observed.shape, f"output[{index}] shape"
        assert expected.dtype == observed.dtype, f"output[{index}] dtype"
        assert torch.isfinite(expected).all().item(), f"ACLNN output[{index}] is nonfinite"
        assert torch.isfinite(observed).all().item(), f"direct output[{index}] is nonfinite"
        # Same production kernels: require exact equality, with no relaxed tolerance.
        torch.testing.assert_close(observed, expected, rtol=0, atol=0, msg=f"output[{index}]")


def check(case, **kwargs):
    ref, dut = calls(case, **kwargs)
    empty = case.cu is not None and any(a == b for a, b in zip(case.cu[:-1], case.cu[1:]))
    reference = reference_result(ref, verify_repeat=empty)
    actual = dut()
    torch.npu.synchronize()
    compare(reference, actual)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("ratio", range(1, 17))
@pytest.mark.parametrize("gate_dtype,beta_dtype", [
    (g, b) for g in (torch.bfloat16, torch.float32)
    for b in (torch.bfloat16, torch.float32)
])
def test_head_ratios_and_dtypes(seed, ratio, gate_dtype, beta_dtype):
    check(Case(seed=seed, ratio=ratio, gate_dtype=gate_dtype, beta_dtype=beta_dtype))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
@pytest.mark.parametrize("tokens,cu", [(1, None), (63, None), (64, None), (65, None),
    (129, None), (192, (0, 64, 192)), (129, (0, 1, 66, 129)), (128, (0, 0, 64, 128))])
def test_boundaries(seed, layout, tokens, cu):
    check(Case(seed=seed, tokens=tokens, layout=layout, cu=cu))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("profile", ["unit_uniform", "unit_normal"])
def test_input_value_profiles(seed, profile):
    check(Case(seed=seed, tokens=129, profile=profile))


def test_metadata_cache_uses_values():
    metadata = torch.tensor([0, 64, 192], dtype=torch.int64)
    for values in ((0, 64, 192), (0, 128, 192), (0, 64, 192)):
        metadata.copy_(torch.tensor(values))
        check(Case(tokens=192), cu_seqlens=metadata)


@pytest.mark.parametrize("cu_kind", [list, tuple, torch.tensor])
@pytest.mark.parametrize("ci_kind", [list, tuple, torch.tensor])
def test_metadata_argument_types(cu_kind, ci_kind):
    check(Case(tokens=192), cu_seqlens=cu_kind([0, 64, 192]),
          chunk_indices=ci_kind([0, 0, 1, 0, 1, 1]))


@pytest.mark.parametrize("invalid", ["layout", "metadata_device"])
def test_argument_conversion_errors(invalid):
    q, k, v, raw, beta, a_log, bias = inputs(Case(tokens=64))
    kwargs = dict(layout="BNSD", use_gate_in_kernel=True, A_log=a_log, dt_bias=bias)
    if invalid == "layout":
        kwargs["layout"] = "invalid"
        reason = "unsupported layout"
    else:
        kwargs["cu_seqlens"] = torch.tensor([0, 64], device=q.device)
        reason = "sequence metadata must be on CPU"
    with pytest.raises(ValueError, match=reason):
        chunk_kda_fwd(q, k, v, raw, beta.transpose(1, 2).contiguous(), 128 ** -0.5, **kwargs)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("layout", ["TND", "NTD"])
def test_packed_rank_three(seed, layout):
    check(Case(seed=seed, tokens=129, layout=layout, cu=(0, 1, 66, 129)))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("safe,gate,save,states,final", [
    (True, True, False, False, False), (False, True, True, False, False),
    (False, False, False, True, True), (True, False, True, False, True),
    (True, True, False, True, True),
])
def test_output_options(seed, safe, gate, save, states, final):
    check(Case(seed=seed, tokens=129), safe_gate=safe, use_gate_in_kernel=gate,
          disable_recompute=save, return_intermediate_states=states,
          output_final_state=final)


@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
def test_multiple_batches(layout):
    check(Case(batch=2, layout=layout, tokens=65, ratio=2))


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float32])
def test_optional_bias(gate_dtype):
    check(Case(tokens=65, gate_dtype=gate_dtype), dt_bias=None)


@pytest.mark.parametrize("spec", [spec for seed in SEEDS for spec in composition_specs(seed)])
def test_composition_keys(spec):
    spec = dict(spec)
    options = spec.pop("options")
    for name in ("gate_dtype", "beta_dtype"):
        spec[name] = {"bf16": torch.bfloat16, "fp32": torch.float32}[spec[name]]
    check(Case(**spec), **options)


@pytest.mark.parametrize("spec", list(generalization_specs()))
def test_generalization_shapes(spec):
    spec = dict(spec)
    options = spec.pop("options", {})
    for name in ("gate_dtype", "beta_dtype"):
        spec[name] = {"bf16": torch.bfloat16, "fp32": torch.float32}[spec[name]]
    check(Case(**spec), **options)


@pytest.mark.parametrize("mutation,pattern", [
    ("chunk", "chunk_size must be 64"), ("dimension", "K/V must be 128"),
    ("q_dtype", "q/k/v must be BF16"), ("g_dtype", "unsupported direct-launch dtype|g/beta must be"),
    ("beta_dtype", "unsupported direct-launch dtype|g/beta must be"),
    ("ratio", "HV/HK must be an integer"),
])
def test_invalid_inputs(mutation, pattern):
    q, k, v, raw, beta, a_log, bias = inputs(Case(tokens=64))
    args = [q, k, v, raw, beta.transpose(1, 2).contiguous(), 128 ** -0.5]
    kwargs = dict(layout="BNSD", use_gate_in_kernel=True, A_log=a_log, dt_bias=bias)
    if mutation == "chunk":
        kwargs["chunk_size"] = 32
    elif mutation == "dimension":
        args[0] = q[..., :64].contiguous()
    elif mutation == "q_dtype":
        args[0] = q.half()
    elif mutation == "g_dtype":
        args[3] = raw.half()
    elif mutation == "beta_dtype":
        args[4] = args[4].half()
    else:
        args[2] = v.repeat(1, 17, 1, 1)
    with pytest.raises(RuntimeError, match=pattern):
        chunk_kda_fwd(*args, **kwargs)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("state_v_first", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_initial_state_and_stream(seed, state_v_first, packed):
    case = Case(seed=seed, tokens=129, cu=(0, 64, 129) if packed else None)
    q, k, v, raw, beta, a_log, bias = inputs(case)
    generator = torch.Generator().manual_seed(seed)
    initial = (torch.randn((2 if packed else 1, 2, 128, 128), generator=generator) * 0.05).npu()
    states = [initial.clone(), initial.clone()]
    common = dict(layout="BNSD", output_final_state=True, cu_seqlens=case.cu,
                  return_intermediate_states=True, state_v_first=state_v_first,
                  safe_gate=True, use_gate_in_kernel=True, A_log=a_log,
                  dt_bias=bias, disable_recompute=True)
    args = q, k, v, raw, beta.transpose(1, 2).contiguous(), 128 ** -0.5
    caller = torch.npu.current_stream()
    results = []
    for function, state in zip((baseline.npu_chunk_kda_fwd, chunk_kda_fwd), states):
        stream = torch.npu.Stream()
        stream.wait_stream(caller)
        with torch.npu.stream(stream):
            results.append(function(*args, initial_state=state, **common))
        caller.wait_stream(stream)
    torch.npu.synchronize()
    compare(*results)
    assert results[0][-1] is states[0] and results[1][-1] is states[1]
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)


def measure_pair(reference, direct, repetitions=100):
    # Alternate order to avoid measuring two different device/clock intervals.
    for _ in range(5):
        reference()
        direct()
    torch.npu.synchronize()
    gc.collect()
    samples = [[], []]
    memory = [[], []]
    for iteration in range(repetitions):
        for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            torch.npu.synchronize()
            allocated = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            begin = time.perf_counter()
            result = (reference, direct)[index]()
            torch.npu.synchronize()
            samples[index].append((time.perf_counter() - begin) * 1000)
            memory[index].append(torch.npu.max_memory_allocated() - allocated)
            del result
    return [statistics.median(x) for x in samples], [max(x) for x in memory]


@pytest.mark.parametrize("tokens,cu", [(11264, None), (65536, tuple(range(0, 65537, 1024)))])
@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("gate_dtype,beta_dtype", [
    (g, b) for g in (torch.bfloat16, torch.float32)
    for b in (torch.bfloat16, torch.float32)
])
def test_model_cases(tokens, cu, save, gate_dtype, beta_dtype):
    ref, dut = calls(Case(tokens=tokens, hk=16, ratio=2, layout="BSND", cu=cu,
                          gate_dtype=gate_dtype, beta_dtype=beta_dtype), disable_recompute=save)
    reference = reference_result(ref)
    actual = dut()
    torch.npu.synchronize()
    compare(reference, actual)
    del reference, actual
    (reference_ms, actual_ms), (reference_bytes, actual_bytes) = measure_pair(ref, dut)
    print(dict(tokens=tokens, save=save, gate=str(gate_dtype), beta=str(beta_dtype),
               aclnn_ms=reference_ms, direct_ms=actual_ms,
               aclnn_bytes=reference_bytes, direct_bytes=actual_bytes))
    assert actual_bytes - reference_bytes <= 200_000_000
    assert actual_ms <= reference_ms * 1.05
