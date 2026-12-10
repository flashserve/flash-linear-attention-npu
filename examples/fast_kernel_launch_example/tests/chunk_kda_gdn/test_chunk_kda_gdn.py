# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Compare complete direct-launch outputs with the unchanged ACLNN Python APIs."""
import gc
import statistics
import time
from dataclasses import dataclass

import pytest
import torch
import torch_npu  # noqa: F401

from ascend_ops import chunk_kda_gdn as direct
from fla_npu.ops import ascendc as baseline


@dataclass(frozen=True)
class Case:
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

    q, k = [normal((1, t, hk, 128)) for _ in range(2)]
    v = normal((1, t, hv, 128))
    raw = torch.randn((1, t, hv, 128), generator=generator).to(case.gate_dtype).npu()
    g = (-(torch.rand((1, t, hv), generator=generator) * 0.02 + 0.002)).to(case.gate_dtype).npu()
    beta = torch.rand((1, t, hv), generator=generator).to(case.beta_dtype).npu()
    a_log = torch.linspace(-6.0, -2.0, hv, device=q.device)
    bias = normal((hv * 128,), torch.float32)
    d_o = normal((1, t, hv, 128))
    if case.layout in ("BNSD", "NTD"):
        q, k, v, raw = [x.transpose(1, 2).contiguous() for x in (q, k, v, raw)]
    if case.layout in ("TND", "NTD"):
        q, k, v, raw, g, beta, d_o = [x.squeeze(0) for x in (q, k, v, raw, g, beta, d_o)]
    return q, k, v, raw, g, beta, a_log, bias, d_o


def calls(case, operator):
    q, k, v, raw, g, beta, a_log, bias, d_o = inputs(case)
    scale = 128 ** -0.5
    metadata = dict(cu_seqlens=case.cu, layout=case.layout)
    if case.cu is not None:
        metadata["chunk_indices"] = tuple(
            item for seq, (begin, end) in enumerate(zip(case.cu[:-1], case.cu[1:]))
            for chunk in range((end - begin + 63) // 64)
            for item in (seq, chunk)
        )
    if operator.startswith("kda"):
        beta_model = beta.transpose(1, 2).contiguous() if case.layout == "BNSD" else beta.transpose(0, 1).contiguous() if case.layout == "NTD" else beta
        args = (q, k, v, raw, beta_model, scale)
        kwargs = dict(metadata, safe_gate=True, use_gate_in_kernel=True,
                      A_log=a_log, dt_bias=bias, disable_recompute=True,
                      output_final_state=True, return_intermediate_states=True)
        if operator == "kda_fwd":
            return (lambda: baseline.npu_chunk_kda_fwd(*args, **kwargs),
                    lambda: direct.chunk_kda_fwd(*args, **kwargs))
        cache = baseline.npu_chunk_kda_fwd(*args, **kwargs)
        # q/k/v follow model layout; raw_g, beta and d_o follow token layout.
        raw_token = raw.transpose(1, 2).contiguous() if case.layout == "BNSD" else raw.transpose(0, 1).contiguous() if case.layout == "NTD" else raw
        args = (q, k, v, beta, cache[2], cache[3], cache[4], cache[5],
                cache[7], cache[8], cache[9], cache[10], d_o, scale)
        kwargs = dict(metadata, raw_g=raw_token, A_log=a_log, dt_bias=bias)
        return (lambda: baseline.npu_chunk_kda_bwd(*args, **kwargs),
                lambda: direct.chunk_kda_bwd(*args, **kwargs))

    kwargs = dict(metadata, scale=scale, output_final_state=True,
                  return_intermediate_states=True)
    args = (q, k, v, g, beta)
    if operator == "gdn_fwd":
        return (lambda: baseline.npu_chunk_gated_delta_rule_fwd(*args, **kwargs),
                lambda: direct.chunk_gdn_fwd(*args, **kwargs))
    cache = baseline.npu_chunk_gated_delta_rule_fwd(*args, **kwargs)
    args = (q, k, v, cache[2].to(case.gate_dtype), beta, cache[3], d_o, scale)
    return (lambda: baseline.npu_chunk_gated_delta_rule_bwd(*args, **metadata),
            lambda: direct.chunk_gdn_bwd(*args, **metadata))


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


@pytest.mark.parametrize("operator", ["kda_fwd", "kda_bwd", "gdn_fwd", "gdn_bwd"])
@pytest.mark.parametrize("ratio", range(1, 17))
@pytest.mark.parametrize("gate_dtype,beta_dtype", [
    (g, b) for g in (torch.bfloat16, torch.float32)
    for b in (torch.bfloat16, torch.float32)
])
def test_head_ratios_and_dtypes(operator, ratio, gate_dtype, beta_dtype):
    ref, dut = calls(Case(ratio=ratio, gate_dtype=gate_dtype, beta_dtype=beta_dtype), operator)
    reference = ref()
    torch.npu.synchronize()
    actual = dut()
    torch.npu.synchronize()
    compare(reference, actual)


@pytest.mark.parametrize("operator", ["kda_fwd", "kda_bwd", "gdn_fwd", "gdn_bwd"])
@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
@pytest.mark.parametrize("tokens,cu", [(1, None), (63, None), (64, None), (65, None),
    (129, None), (192, (0, 64, 192)), (129, (0, 1, 66, 129)), (128, (0, 0, 64, 128))])
def test_boundaries(operator, layout, tokens, cu):
    ref, dut = calls(Case(tokens=tokens, layout=layout, cu=cu), operator)
    reference = ref()
    torch.npu.synchronize()
    actual = dut()
    torch.npu.synchronize()
    compare(reference, actual)


@pytest.mark.parametrize("operator", ["kda_fwd", "kda_bwd", "gdn_fwd", "gdn_bwd"])
@pytest.mark.parametrize("profile", ["unit_uniform", "unit_normal"])
def test_input_value_profiles(operator, profile):
    ref, dut = calls(Case(tokens=129, profile=profile), operator)
    reference = ref()
    torch.npu.synchronize()
    actual = dut()
    torch.npu.synchronize()
    compare(reference, actual)


@pytest.mark.parametrize("operator", ["kda_fwd", "kda_bwd", "gdn_fwd", "gdn_bwd"])
def test_metadata_cache_uses_values(operator):
    for cu in ((0, 64, 192), (0, 128, 192), (0, 64, 192)):
        ref, dut = calls(Case(tokens=192, cu=cu), operator)
        reference = ref()
        torch.npu.synchronize()
        actual = dut()
        torch.npu.synchronize()
        compare(reference, actual)


@pytest.mark.parametrize("operator", ["kda_fwd", "kda_bwd"])
@pytest.mark.parametrize("layout", ["TND", "NTD"])
def test_packed_rank_three(operator, layout):
    ref, dut = calls(Case(tokens=129, layout=layout, cu=(0, 1, 66, 129)), operator)
    reference = ref()
    torch.npu.synchronize()
    actual = dut()
    torch.npu.synchronize()
    compare(reference, actual)


@pytest.mark.parametrize("operator,state_dtype", [
    ("kda_fwd", torch.float32), ("gdn_fwd", torch.float32),
    ("gdn_fwd", torch.bfloat16),
])
@pytest.mark.parametrize("state_v_first", [False, True])
def test_initial_state_and_stream(operator, state_dtype, state_v_first):
    q, k, v, raw, g, beta, a_log, bias, _ = inputs(Case(tokens=129))
    generator = torch.Generator().manual_seed(31415)
    initial = (torch.randn((1, 2, 128, 128), generator=generator) * 0.05).to(state_dtype).npu()
    states = [initial.clone(), initial.clone()]
    common = dict(layout="BNSD", output_final_state=True,
                  return_intermediate_states=True, state_v_first=state_v_first)
    if operator == "kda_fwd":
        funcs = baseline.npu_chunk_kda_fwd, direct.chunk_kda_fwd
        args = q, k, v, raw, beta.transpose(1, 2).contiguous(), 128 ** -0.5
        common.update(safe_gate=True, use_gate_in_kernel=True,
                      A_log=a_log, dt_bias=bias, disable_recompute=True)
    else:
        funcs = baseline.npu_chunk_gated_delta_rule_fwd, direct.chunk_gdn_fwd
        args = q, k, v, g, beta
    caller = torch.npu.current_stream()
    results = []
    for function, state in zip(funcs, states):
        stream = torch.npu.Stream()
        stream.wait_stream(caller)
        with torch.npu.stream(stream):
            results.append(function(*args, initial_state=state, **common))
        caller.wait_stream(stream)
    torch.npu.synchronize()
    compare(*results)
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)


def measure(call, repetitions=10):
    for _ in range(3):
        call()
    torch.npu.synchronize()
    gc.collect()
    torch.npu.reset_peak_memory_stats()
    allocated = torch.npu.memory_allocated()
    samples = []
    for _ in range(repetitions):
        torch.npu.synchronize()
        begin = time.perf_counter()
        result = call()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - begin) * 1000)
        del result
    return statistics.median(samples), torch.npu.max_memory_allocated() - allocated


@pytest.mark.parametrize("operator", ["kda_fwd", "kda_bwd", "gdn_fwd", "gdn_bwd"])
@pytest.mark.parametrize("tokens,cu", [(11264, None), (65536, tuple(range(0, 65537, 1024)))])
def test_model_cases(operator, tokens, cu):
    ref, dut = calls(Case(tokens=tokens, hk=16, ratio=2, layout="BSND", cu=cu), operator)
    reference = ref()
    torch.npu.synchronize()
    actual = dut()
    torch.npu.synchronize()
    compare(reference, actual)
    del reference, actual
    reference_ms, reference_bytes = measure(ref)
    actual_ms, actual_bytes = measure(dut)
    print(dict(operator=operator, tokens=tokens, aclnn_ms=reference_ms,
               direct_ms=actual_ms, aclnn_bytes=reference_bytes, direct_bytes=actual_bytes))
    assert actual_bytes - reference_bytes <= 200_000_000
    assert actual_ms <= reference_ms
