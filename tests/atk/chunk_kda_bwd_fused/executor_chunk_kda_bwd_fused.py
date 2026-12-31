"""ATK executor for the restricted chunk32 fused backward V2 route.

The input/cache generation is inherited from the worktool A2 executor.
Only the fused chunk size and public-cache no-W reference/DUT contracts differ.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import torch

OP_NAME = "chunk_kda_bwd_fused"


torch.set_num_threads(max(1, int(os.environ.get("KDA_BWD_ATK_CPU_THREADS", "1"))))

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
OUTPUT_NAMES = ("dq", "dk", "dv", "db", "dg", "dh0", "dA", "dbias")


def _case_spec(input_data) -> dict[str, Any]:
    raw = input_data.kwargs["case_spec"]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        spec = json.loads(raw)
    elif isinstance(raw, dict):
        spec = raw
    else:
        raise TypeError("case_spec must be a JSON string or dict")
    if int(spec.get("chunk_size", 0)) != 32:
        raise ValueError("the fused executor requires chunk_size=32")
    return spec


def sequences(spec: dict[str, Any]):
    """Yield ``(batch, token_begin, token_end, global_chunk_begin)``."""

    if spec["mode"] == "dense":
        return [(batch, 0, int(spec["T"]), 0) for batch in range(int(spec["B"]))]
    result = []
    token_begin = 0
    chunk_begin = 0
    for length in spec["seqlens"]:
        length = int(length)
        if length:
            result.append((0, token_begin, token_begin + length, chunk_begin))
        token_begin += length
        chunk_begin += (length + 31) // 32
    return result


def _scores(q: torch.Tensor, k: torch.Tensor, cumulative: torch.Tensor):
    """Causal QK/KK scores using natural-log cumulative gates."""

    tokens = q.shape[0]
    causal = torch.ones(tokens, tokens, dtype=torch.bool, device=q.device).tril()
    difference = cumulative[:, None, :] - cumulative[None, :, :]
    decay = torch.exp(difference.masked_fill(~causal[..., None], 0))
    decay = decay * causal[..., None]
    qk = (q[:, None, :] * k[None, :, :] * decay).sum(-1)
    kk = (k[:, None, :] * k[None, :, :] * decay).sum(-1)
    return qk, kk, decay


def _randn(
    generator: torch.Generator,
    shape,
    std: float,
    mean: float = 0.0,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return (torch.randn(shape, generator=generator) * std + mean).to(dtype)


def build_inputs(spec: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic public inputs in canonical CPU head-major layout."""

    generator = torch.Generator(device="cpu").manual_seed(int(spec["seed"]))
    shape = (int(spec["B"]), int(spec["H"]), int(spec["T"]), 128)
    x: dict[str, Any] = {
        name: _randn(generator, shape, float(spec["qk_std"]))
        for name in ("q", "k")
    }
    for name in ("q", "k"):
        rstd = torch.rsqrt(x[name].float().square().sum(-1) + 1e-6)
        x[f"{name}_rstd"] = rstd if spec["with_l2"] else None
        if spec["with_l2"]:
            x[name] = (x[name].float() * rstd[..., None]).to(torch.bfloat16)

    x["v"] = _randn(generator, shape, float(spec["v_std"]))
    x["d_o"] = _randn(generator, shape, float(spec["do_std"]))
    beta_low, beta_high = (float(value) for value in spec["beta_range"])
    # Preserve the configured effective-beta range, then apply sigmoid to the actual input logits.
    sample = torch.rand(shape[:-1], generator=generator) * (beta_high - beta_low) + beta_low
    beta_dtype = DTYPES[spec["beta_dtype"]]
    if spec["use_beta_sigmoid_in_kernel"]:
        factor = 2 if spec["allow_neg_eigval"] else 1
        x["beta_logits"] = torch.logit(sample / factor).to(beta_dtype)
        x["beta"] = torch.sigmoid(x["beta_logits"].float()) * factor
    else:
        x["beta"] = sample.to(beta_dtype)
    x["raw_g"] = _randn(
        generator,
        shape,
        float(spec["raw_g_std"]),
        float(spec["raw_g_mean"]),
        DTYPES[str(spec["raw_g_dtype"])],
    )
    x["A_log"] = _randn(
        generator, (int(spec["H"]),), 0.2, -0.5, DTYPES[str(spec["a_log_dtype"])]
    )
    x["dt_bias"] = (
        _randn(generator, (int(spec["H"]), 128), 0.15, dtype=torch.float32)
        if spec["with_bias"] else None
    )

    cache_dtype = torch.bfloat16
    calc_dtype = torch.float32
    if spec["mode"] == "varlen":
        chunk_count = sum((int(length) + 31) // 32 for length in spec["seqlens"])
    else:
        chunk_count = (int(spec["T"]) + 31) // 32
    for name in ("w", "qg", "kg", "v_new"):
        x[name] = torch.zeros(shape, dtype=cache_dtype)
    x["gk"] = torch.zeros(shape, dtype=calc_dtype)
    for name in ("Aqk", "Akk"):
        x[name] = torch.zeros((*shape[:-1], 32), dtype=cache_dtype)
    x["h"] = torch.zeros(
        (int(spec["B"]), chunk_count, int(spec["H"]), 128, 128),
        dtype=cache_dtype,
    )

    for batch, token_begin, token_end, chunk_begin in sequences(spec):
        for head in range(int(spec["H"])):
            state = torch.zeros((128, 128), dtype=calc_dtype)
            for chunk, start in enumerate(range(token_begin, token_end, 32), chunk_begin):
                end = min(start + 32, token_end)
                index = (batch, head, slice(start, end))
                q, k, v, beta, raw_g = (
                    x[name][index].to(calc_dtype)
                    for name in ("q", "k", "v", "beta", "raw_g")
                )
                bias = 0 if x["dt_bias"] is None else x["dt_bias"][head].to(calc_dtype)
                eig = x["A_log"][head].to(calc_dtype).exp()
                gate = float(spec["lower_bound"]) * torch.sigmoid(eig * (raw_g + bias))
                cumulative = gate.cumsum(0)
                qk, kk, _ = _scores(q, k, cumulative)
                identity = torch.eye(end - start, dtype=calc_dtype)
                inverse = torch.linalg.solve_triangular(
                    identity + (beta[:, None] * kk).tril(-1), identity, upper=False
                )
                # These tensors are public forward caches.  The normal path
                # intentionally stores their BF16 values before the backward.
                inverse = inverse.to(cache_dtype).to(calc_dtype)
                w = (inverse @ (beta[:, None] * k * cumulative.exp())).to(cache_dtype).to(calc_dtype)
                u = (inverse @ (beta[:, None] * v)).to(cache_dtype).to(calc_dtype)
                # The public chunk32 qg slot holds the scaled BF16 cache.
                qg = (q * cumulative.exp()).to(cache_dtype).to(calc_dtype) * float(spec["scale"])
                kg = (k * (cumulative[-1] - cumulative).exp()).to(cache_dtype).to(calc_dtype)
                x["h"][batch, chunk, head] = state.to(cache_dtype)
                v_new = (u - w @ state.to(cache_dtype).to(calc_dtype)).to(cache_dtype).to(calc_dtype)
                x["Aqk"][index][..., : end - start] = (qk * float(spec["scale"])).to(cache_dtype)
                x["Akk"][index][..., : end - start] = inverse
                x["gk"][index] = cumulative / math.log(2)
                for name, value in (("w", w), ("qg", qg), ("kg", kg), ("v_new", v_new)):
                    x[name][index] = value
                state = cumulative[-1].exp()[:, None] * state + kg.T @ v_new
    return x


def recompute_cpu_caches(
    inputs: dict[str, Any], spec: dict[str, Any], high_precision: bool
) -> dict[str, Any]:
    """Recreate gk/w/qg/kg/v_new/h without using DUT outputs."""

    x = dict(inputs)
    calc_dtype = torch.float64 if high_precision else torch.float32
    cache_dtype = torch.float64 if high_precision else torch.bfloat16
    for name in ("w", "qg", "kg", "v_new", "h"):
        x[name] = torch.empty_like(inputs[name], dtype=cache_dtype)
    x["gk"] = torch.empty_like(inputs["gk"], dtype=calc_dtype)

    def quantize(value: torch.Tensor) -> torch.Tensor:
        return value.to(cache_dtype).to(calc_dtype)

    for batch, token_begin, token_end, chunk_begin in sequences(spec):
        for head in range(int(spec["H"])):
            state = torch.zeros((128, 128), dtype=calc_dtype)
            for chunk, start in enumerate(range(token_begin, token_end, 32), chunk_begin):
                end = min(start + 32, token_end)
                index = (batch, head, slice(start, end))
                q, k, v, beta, raw_g = (
                    x[name][index].to(calc_dtype)
                    for name in ("q", "k", "v", "beta", "raw_g")
                )
                bias = 0 if x["dt_bias"] is None else x["dt_bias"][head].to(calc_dtype)
                eig = x["A_log"][head].to(calc_dtype).exp()
                cumulative = (
                    float(spec["lower_bound"]) * torch.sigmoid(eig * (raw_g + bias))
                ).cumsum(0)
                inverse = x["Akk"][index][..., : end - start].to(calc_dtype)
                w = quantize(inverse @ quantize(beta[:, None] * k * cumulative.exp()))
                u = quantize(inverse @ quantize(beta[:, None] * v))
                qg = quantize(q * cumulative.exp()) * float(spec["scale"])
                kg = quantize(k * (cumulative[-1] - cumulative).exp())
                x["h"][batch, chunk, head] = state.to(cache_dtype)
                v_new = quantize(u - w @ quantize(state))
                for name, value in (("w", w), ("qg", qg), ("kg", kg), ("v_new", v_new)):
                    x[name][index] = value
                x["gk"][index] = cumulative / math.log(2)
                state = cumulative[-1].exp()[:, None] * state + kg.T @ v_new
    return x


def _beta_backward_factor(beta: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "plain":
        return torch.ones_like(beta)
    if mode == "sigmoid":
        return beta * (1 - beta)
    if mode == "two_sigmoid":
        return beta * (1 - beta / 2)
    raise ValueError(f"unknown beta mode {mode!r}")


def _format_token_output(value: torch.Tensor, spec: dict[str, Any], *, gate=False) -> torch.Tensor:
    token_major = gate or spec["layout"] in {"BSND", "TND"}
    if token_major:
        value = value.transpose(1, 2).contiguous()
    if spec["mode"] == "varlen":
        value = value.squeeze(0)
    return value


def round_bfloat16(value):
    """Round FP64 once, including subnormals; torch's cast can pass through FP32."""
    _, exponent = torch.frexp(value)
    step = (exponent - 8).clamp(min=-133)
    rounded = torch.ldexp(torch.ldexp(value, -step).round(), step)
    return rounded.bfloat16()


def _paired_mm(a, b, *, split_rhs=True):
    """BF16 products with FP32 accumulation, omitting the low-by-low term."""
    if a.dtype == torch.float64:
        return a @ b
    ah = a.bfloat16().float()
    al = (a - ah).bfloat16().float()
    if not split_rhs:
        # H and v_new are already BF16 caches.
        return ah @ b + al @ b
    bh = b.bfloat16().float()
    bl = (b - bh).bfloat16().float()
    return ah @ bl + al @ bh + ah @ bh


def _gate_backward(dg, raw, log_a, lower_bound):
    # Reverse the cumulative gate within this chunk.
    suffix = torch.zeros_like(dg[0])
    scan = torch.empty_like(dg)
    for row in reversed(range(len(dg))):
        suffix = suffix + dg[row]
        scan[row] = suffix

    # Split exp(log_a) across two factors to avoid FP32 overflow.
    half_scale = (log_a * 0.5).exp()
    u = -raw.abs() * half_scale * half_scale
    r = ((log_a + u) * 0.5).exp() / (1 + u.exp())
    return scan * r * r * lower_bound


INTRA_ROWS = 16


def _exp2(value):
    return (value * math.log(2)).exp()


def _intra_backward(q, k, g, beta, d_aqk, d_lower):
    """Center the gate exponents in each row tile before forming products."""
    rows = len(q)
    aq_lower = d_aqk.tril(-1)
    local_q, left, right = (torch.empty_like(k) for _ in range(3))
    for start in range(0, rows, INTRA_ROWS):
        end = min(start + INTRA_ROWS, rows)
        center = (g[start] + g[end - 1]) * .5
        factor = _exp2(g[start:end] - center)
        neg = k[:end] * _exp2(center - g[:end])
        pos = _exp2(g[start:] - center)
        local_q[start:end] = _paired_mm(aq_lower[start:end, :end], neg) * factor
        left[start:end] = _paired_mm(d_lower[start:end, :end], neg) * factor
        right[start:end] = (
            _paired_mm(aq_lower[start:, start:end].T, q[start:] * pos)
            + _paired_mm(d_lower[start:, start:end].T, k[start:] * pos * beta[start:, None])
        ) / factor
    return local_q, left, right


def _accumulate_gate(dg, raw, partial_a, partial_bias):
    """Reduce each half chunk separately in the reference compute dtype."""
    for lane, start in enumerate(range(0, len(dg), INTRA_ROWS)):
        acc = dg.new_zeros(64)
        dbias = dg.new_zeros(128)
        for row in reversed(range(start, min(start + INTRA_ROWS, len(dg)))):
            dbias += dg[row]
            product = dg[row] * raw[row]
            acc += product[::2]
            acc += product[1::2]
        partial_a[lane] += acc.sum()
        partial_bias[lane] += dbias


def cpu_reference(
    inputs: dict[str, Any], spec: dict[str, Any], high_precision: bool = True
):
    """Analytic full backward through Prepare, Dhu and Finalize semantics."""

    calc_dtype = torch.float64 if high_precision else torch.float32

    def mm(a, b):
        if high_precision:
            return a @ b
        return a.bfloat16().float() @ b.bfloat16().float()

    x = inputs
    if not spec["disable_recompute"]:
        x = recompute_cpu_caches(inputs, spec, high_precision)
    out = {
        name: torch.zeros_like(x[source], dtype=calc_dtype)
        for name, source in (
            ("dq", "q"), ("dk", "k"), ("dv", "v"),
            ("db", "beta"), ("dg", "raw_g"), ("dA", "A_log"),
        )
    }
    out["dh0"] = None
    out["dbias"] = (
        None if x["dt_bias"] is None else torch.zeros_like(x["dt_bias"], dtype=calc_dtype)
    )

    for batch, token_begin, token_end, chunk_begin in sequences(spec):
        for head in range(int(spec["H"])):
            dh = torch.zeros((128, 128), dtype=calc_dtype)
            partial_a = torch.zeros(2, dtype=calc_dtype)
            partial_bias = torch.zeros((2, 128), dtype=calc_dtype)
            spans = list(enumerate(range(token_begin, token_end, 32), chunk_begin))
            for chunk, start in reversed(spans):
                end = min(start + 32, token_end)
                index = (batch, head, slice(start, end))
                q, k, v, beta, raw_g, d_o, v_new, qg, kg = (
                    x[name][index].to(calc_dtype)
                    for name in (
                        "q", "k", "v", "beta", "raw_g", "d_o",
                        "v_new", "qg", "kg",
                    )
                )
                g = x["gk"][index].to(calc_dtype)
                h = x["h"][batch, chunk, head].to(calc_dtype)
                aqk = x["Aqk"][index][..., : end - start].to(calc_dtype)
                inverse = x["Akk"][index][..., : end - start].to(calc_dtype)

                # Prepare and reverse state scan. Only the matmul view of dH is rounded.
                e = _exp2(g)
                d_aqk = mm(d_o, v_new.T).tril() * spec["scale"]
                d_qg = mm(d_o, h.T)
                dh_tile = dh if high_precision else dh.bfloat16().float()
                ds = mm(aqk.T, d_o) + mm(kg, dh_tile)
                p = mm(inverse.T, ds)
                dh_previous = (
                    dh * e[-1, :, None] + mm(qg.T, d_o)
                    - mm((k * e * beta[:, None]).T, p)
                )

                # Finalize state contributions and intra-chunk derivatives.
                dkg = _paired_mm(p, h.T, split_rhs=False)
                d_lower = -_paired_mm(p, v_new.T, split_rhs=False).tril(-1)
                state = mm(v_new, dh_tile.T) * _exp2(g[-1] - g)
                dq = spec["scale"] * d_qg * e
                dk = state - dkg * e * beta[:, None]
                dv = beta[:, None] * p
                db = (v * p).sum(-1) - (dkg * e * k).sum(-1)
                dg = -k * state - dkg * e * k * beta[:, None]
                dg[-1] += (k * state).sum(0) + e[-1] * (h * dh_tile).sum(-1)
                dg += q * dq
                local_q, left, right = _intra_backward(q, k, g, beta, d_aqk, d_lower)
                diag = d_aqk.diag()[:, None]
                dq = dq + local_q + diag * k
                dk = dk + beta[:, None] * left + right + diag * q
                db = db + (left * k).sum(-1)
                dg = dg + q * local_q + k * (beta[:, None] * left) - k * right

                bias = 0 if x["dt_bias"] is None else x["dt_bias"][head].to(calc_dtype)
                raw_bias = raw_g + bias
                d_raw = _gate_backward(dg, raw_bias, x["A_log"][head].to(calc_dtype), spec["lower_bound"])
                _accumulate_gate(d_raw, raw_bias, partial_a, partial_bias)

                if spec["with_l2"]:
                    dq = (
                        dq - q * (dq * q).sum(-1, keepdim=True)
                    ) * x["q_rstd"][index].to(calc_dtype)[..., None]
                    dk = (
                        dk - k * (dk * k).sum(-1, keepdim=True)
                    ) * x["k_rstd"][index].to(calc_dtype)[..., None]

                db = db * _beta_backward_factor(beta, str(spec["beta_mode"]))
                for name, value in (
                    ("dq", dq), ("dk", dk), ("dv", dv),
                    ("db", db), ("dg", d_raw),
                ):
                    out[name][index] = value
                dh = dh_previous
            for lane in range(2):
                out["dA"][head] += partial_a[lane]
                if out["dbias"] is not None:
                    out["dbias"][head] += partial_bias[lane]

    for name in ("dq", "dk", "dv", "db", "dg"):
        out[name] = _format_token_output(out[name], spec, gate=name in {"db", "dg"})
    return tuple(out[name] for name in OUTPUT_NAMES)


def _external_input_token(value: torch.Tensor, spec: dict[str, Any]) -> torch.Tensor:
    token_major = spec["layout"] in {"BSND", "TND"}
    if token_major:
        value = value.transpose(1, 2).contiguous()
    if spec["mode"] == "varlen":
        value = value.squeeze(0)
    return value


def npu_inputs(
    cpu_inputs: dict[str, Any], spec: dict[str, Any], device: torch.device
) -> dict[str, Any]:
    """Convert canonical CPU inputs to the exact public physical layouts."""

    packed = spec["mode"] == "varlen"
    external = {"v"}
    if not spec["with_l2"]:
        external.update(("q", "k"))
    absent_recompute_caches = {"gk", "w", "qg", "kg", "v_new", "h"}
    result: dict[str, Any] = {}
    for name, value in cpu_inputs.items():
        if name == "beta_logits":
            continue
        if not spec["disable_recompute"] and name in absent_recompute_caches:
            result[name] = None
            continue
        if value is None:
            result[name] = None
            continue
        if name in {"d_o", "raw_g", "beta"}:
            if name == "beta" and spec["use_beta_sigmoid_in_kernel"]:
                result["beta_eff"] = (value.squeeze(0) if packed else value).float().contiguous().to(device)
                value = cpu_inputs["beta_logits"]
            value = value.transpose(1, 2).contiguous()
            if packed:
                value = value.squeeze(0)
        elif name in external:
            value = _external_input_token(value, spec)
        elif packed and name not in {"A_log", "dt_bias"}:
            value = value.squeeze(0)
        result[name] = value.contiguous().to(device)

    # The chunk32 fused DUT consumes qgScaled and does not read W.
    if spec["disable_recompute"]:
        result["w"] = None

    cu_seqlens = None
    chunk_indices = None
    if packed:
        cu_seqlens = [0]
        explicit_indices = []
        for sequence, length in enumerate(spec["seqlens"]):
            cu_seqlens.append(cu_seqlens[-1] + int(length))
            for chunk in range((int(length) + 31) // 32):
                explicit_indices.extend((sequence, chunk))
        if spec["metadata"] == "explicit":
            chunk_indices = explicit_indices

    result.update(
        scale=float(spec["scale"]),
        chunk_size=32,
        safe_gate=True,
        use_gate_in_kernel=True,
        lower_bound=float(spec["lower_bound"]),
        disable_recompute=bool(spec["disable_recompute"]),
        use_exp2=True,
        state_v_first=False,
        implementation=str(spec["implementation"]),
        layout=str(spec["layout"]),
        use_beta_sigmoid_in_kernel=bool(spec["use_beta_sigmoid_in_kernel"]),
        allow_neg_eigval=bool(spec["allow_neg_eigval"]),
        initial_state=None,
        dht=None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return result


def _finite_outputs(outputs, *, probe_device: bool = True):
    if len(outputs) != 8 or outputs[5] is not None:
        raise RuntimeError("chunk_kda_bwd output contract drift: expected 8 slots and dh0=None")
    visible = []
    for name, value in zip(OUTPUT_NAMES, outputs):
        if value is None:
            if name not in {"dh0", "dbias"}:
                raise RuntimeError(f"missing required output {name}")
            continue
        probe = value.detach()
        if probe_device and probe.device.type != "cpu":
            probe = probe.cpu()
        if probe.is_floating_point() and not torch.isfinite(probe.float()).all().item():
            raise FloatingPointError(f"{OP_NAME}: non-finite output {name}")
        visible.append(value)
    return tuple(visible)


def _cast_cpu_outputs_to_abi(outputs, spec):
    """Keep FP64 golden math, but expose the same dtypes as the public ABI."""

    result = []
    for name, value in zip(OUTPUT_NAMES, outputs):
        if value is None:
            result.append(None)
        elif name in {"dq", "dk", "dv"}:
            result.append(round_bfloat16(value) if value.dtype == torch.float64 else value.to(torch.bfloat16))
        elif name in {"db", "dg"}:
            result.append(value.to(DTYPES[spec["beta_dtype" if name == "db" else "raw_g_dtype"]]))
        else:
            result.append(value.to(torch.float32))
    return tuple(result)


def run_cpu(spec: dict[str, Any]):
    return cpu_reference(build_inputs(spec), spec, high_precision=True)


def run_npu(spec: dict[str, Any], marker: torch.Tensor):
    cpu = build_inputs(spec)
    values = npu_inputs(cpu, spec, marker.device)
    from fla_npu.ops.ascendc import chunk_kda_bwd

    return chunk_kda_bwd(**values)


try:
    from atk.configs.dataset_config import InputDataset
    from atk.configs.results_config import TaskResult
    from atk.tasks.api_execute import register
    from atk.tasks.api_execute.base_api import BaseApi
except ModuleNotFoundError as exc:
    if exc.name not in {"atk", "atk.configs", "atk.tasks"}:
        raise
else:
    @register("executor_chunk_kda_bwd_fused")
    class FunctionApi(BaseApi):
        def __init__(self, task_result: TaskResult):
            super().__init__(task_result)
            self.spec = None
            self.prepared = None
            self.prepared_id = None

        def init_by_input_data(self, input_data: InputDataset):
            spec = _case_spec(input_data)
            cpu = build_inputs(spec)
            if self.device in {"npu", "pyaclnn"}:
                self.prepared = npu_inputs(
                    cpu, spec, input_data.kwargs["low_precision_marker"].device
                )
            elif self.device == "cpu":
                self.prepared = cpu
            else:
                raise RuntimeError(
                    f"{OP_NAME} supports only NPU DUT and CPU golden nodes, "
                    f"got {self.device!r}"
                )
            self.spec = spec
            self.prepared_id = int(spec["case_id"])

        def __call__(self, input_data: InputDataset, with_output: bool = False):
            del with_output
            runtime_id = int(input_data.kwargs["case_id"])
            if self.prepared is None or self.prepared_id != runtime_id:
                self.init_by_input_data(input_data)
            if self.device in {"npu", "pyaclnn"}:
                from fla_npu.ops.ascendc import chunk_kda_bwd

                outputs = chunk_kda_bwd(**self.prepared)
                return _finite_outputs(outputs, probe_device=True)
            if self.device == "cpu":
                high = bool(self.task_result.is_benchmark_task)
                print(f"DUAL_ROLE case={runtime_id} golden={high}", flush=True)
                outputs = cpu_reference(self.prepared, self.spec, high_precision=high)
                if not high:
                    outputs = _cast_cpu_outputs_to_abi(outputs, self.spec)
                return _finite_outputs(outputs, probe_device=False)
            raise AssertionError("unreachable device branch")
