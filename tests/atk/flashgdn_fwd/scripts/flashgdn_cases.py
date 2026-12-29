# SPDX-License-Identifier: BSD-3-Clause
"""Fixed development cases. Layout names describe Q/K/V only."""

from dataclasses import dataclass
from itertools import accumulate

import torch


@dataclass(frozen=True)
class Case:
    tokens: int
    layout: str = None
    batch: int = 1
    hk: int = 1
    hv: int = 1
    cu: tuple = None
    chunk: int = 32
    g_dtype: str = "fp32"
    beta_dtype: str = "fp32"
    initial: str = None
    scale: float = None
    norm: bool = False
    gate: bool = False
    sigmoid: bool = False
    negative: bool = False
    save: bool = False
    states: bool = False
    v_first: bool = False
    no_bias: bool = False
    output_final_state: bool = True
    step2: bool = False

    def kwargs(self):
        values = dict(layout=self.layout, cu_seqlens=list(self.cu) if self.cu else None,
                      chunk_size=self.chunk, scale=self.scale, use_qk_l2norm_in_kernel=self.norm,
                      use_gate_in_kernel=self.gate, use_beta_sigmoid_in_kernel=self.sigmoid,
                      allow_neg_eigval=self.negative, disable_recompute=self.save,
                      return_intermediate_states=self.states, state_v_first=self.v_first,
                      output_final_state=self.output_final_state)
        if self.cu and self.layout in ("BNSD", "BSND"):
            values["chunk_indices"] = [value for seq, (a, b) in enumerate(zip(self.cu, self.cu[1:]))
                                       for block in range((b - a + 31) // 32) for value in (seq, block)]
        return values


CASES = {
    "default": Case(32, "BNSD", save=True, output_final_state=False),
    "dense": Case(65, "BSND", batch=2, hk=2, hv=4, scale=0.125),
    "heads": Case(31, "BNSD", hk=2, hv=2),
    "packed": Case(35, "TND", hv=2, cu=(0, 1, 1, 35)),
    "packed_heads": Case(66, "NTD", hk=2, hv=4, cu=(0, 32, 65, 66)),
    "initial": Case(33, "BSND", batch=2, initial="fp32"),
    "packed_bnsd": Case(64, "BNSD", hk=2, hv=4, cu=(0, 0, 1, 64), save=True, output_final_state=False),
    "states": Case(97, "BNSD", hv=2, states=True, initial="bf16", v_first=True),
    "alias32": Case(34, "NTD", hk=2, hv=4, cu=(0, 0, 33, 34, 34), save=True, beta_dtype="bf16"),
    "alias_dense": Case(129, "BNSD", batch=2, hk=2, hv=2, g_dtype="bf16", save=True),
    "sigmoid": Case(1, "BSND", sigmoid=True, negative=True, beta_dtype="bf16"),
    "recompute": Case(37, "TND", hv=2, cu=(0, 3, 37), norm=True, sigmoid=True, gate=True),
    "full32": Case(67, "BSND", batch=2, hk=2, hv=4, norm=True, gate=True, sigmoid=True,
                   negative=True, save=True, states=True, initial="fp32", v_first=True),
    "full_ntd": Case(132, "NTD", hk=2, hv=4, cu=(0, 65, 65, 68, 132), norm=True,
                   gate=True, sigmoid=True, save=True, states=True, initial="bf16", v_first=True,
                   g_dtype="bf16", beta_dtype="bf16"),
    "full_tnd": Case(162, "TND", hv=2, cu=(0, 0, 129, 162, 162), norm=True,
                    gate=True, sigmoid=True, negative=True, save=True, states=True, beta_dtype="bf16"),
    "norm": Case(66, "BNSD", hk=2, hv=2, norm=True, states=True, save=True),
    "gate": Case(35, "TND", hv=2, cu=(0, 33, 35), gate=True, save=True, states=True,
                 g_dtype="bf16", initial="fp32"),
    "g1": Case(65, "BSND", hk=2, hv=4, gate=True, no_bias=True, save=True),
    "noht": Case(33, output_final_state=False),
    "vk_noht": Case(67, "BNSD", hk=2, hv=4, norm=True, gate=True, sigmoid=True, initial="fp32",
                    v_first=True, output_final_state=False, states=True, save=True),
    "step2": Case(35, "BSND", batch=2, hk=2, hv=4, step2=True),
    "g1_step2": Case(68, "NTD", hk=2, hv=4, cu=(0, 33, 33, 68), gate=True, no_bias=True,
                    initial="bf16", output_final_state=False, states=True, save=True, step2=True),
}

PERF_CU = tuple(accumulate((0,) + (769, 1279) * 8))
PERF_CASES = {
    "perf1": Case(8192, "BSND", hk=16, hv=32),
    "perf2": Case(16384, "BSND", batch=2, hk=8, hv=16),
    "perf3": Case(32768, "BSND", batch=4, hk=4, hv=8),
    "perf4": Case(16384, "TND", hk=16, hv=32, cu=PERF_CU),
    "perf5": Case(16384, "TND", hk=16, hv=48, cu=PERF_CU),
    "perf6": Case(16384, "TND", hk=16, hv=128, cu=PERF_CU),
}

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def tensor_specs(case):
    """Yield public name, physical shape, dtype and uniform range."""
    batch = () if case.cu and case.layout in (None, "TND", "NTD") else (case.batch,)
    shape = (*batch, case.tokens, case.hv)
    for name, heads in (("q", case.hk), ("k", case.hk), ("v", case.hv)):
        axes = (heads, case.tokens) if case.layout in ("BNSD", "NTD") else (case.tokens, heads)
        bound = 0.5 if name == "v" else (1.0 if case.norm else 0.15)
        yield name, (*batch, *axes, 128), "bf16", (-bound, bound)
    yield "g", shape, case.g_dtype, (-2.0, 1.0) if case.gate else (-0.1, -0.005)
    yield "beta", shape, case.beta_dtype, (-1.0, 1.0) if case.sigmoid else (0.2, 0.8)
    if case.initial:
        sequences = len(case.cu) - 1 if case.cu else case.batch
        yield "initial_state", (sequences, case.hv, 128, 128), case.initial, (-0.125, 0.125)
    if case.gate:
        yield "a_log", (case.hv,), "fp32", (-3.0, -1.0)
        if not case.no_bias:
            yield "dt_bias", (case.hv,), "fp32", (-0.5, 0.5)


def step2_views(values):
    """Use after transfer: copying a CPU view to the device can densify it."""
    result = dict(values)
    for name in ("q", "k", "v"):
        x = values[name]
        storage = x.new_full((*x.shape[:-1], x.shape[-1] * 2), 13)
        view = storage[..., ::2]
        view.copy_(x)
        if view.stride(-1) != 2 or view.is_contiguous():
            raise RuntimeError(f"{name}: expected non-contiguous last stride 2")
        result[name] = view
    return result


def make_inputs(case, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    result = case.kwargs()
    for name, shape, dtype, bounds in tensor_specs(case):
        if case in PERF_CASES.values():
            if name in ("q", "k", "v"):
                raw = torch.randn(shape, generator=rng)
                if name != "v":
                    raw.div_(128 ** 0.5)
            elif name == "g":
                raw = -(0.01 + 0.09 * torch.rand(shape, generator=rng))
            else:
                raw = 0.1 + 0.8 * torch.rand(shape, generator=rng)
        else:
            raw = torch.empty(shape, dtype=torch.float32, device="cpu").uniform_(*bounds, generator=rng)
        result[name] = raw.to(DTYPES[dtype])
    return result
