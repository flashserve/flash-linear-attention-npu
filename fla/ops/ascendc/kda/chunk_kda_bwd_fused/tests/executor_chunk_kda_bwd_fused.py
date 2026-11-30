"""ATK executor for the restricted chunk32 fused backward V2 route.

The DUT is the public ``fla_npu.ops.ascendc.chunk_kda_bwd`` entry point.  The
CPU roles read an independent NumPy recurrence golden; no forward or backward
NPU sub-operator participates in reference generation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
OP_NAME = "chunk_kda_bwd_fused"
OUTPUT_NAMES = ("dq", "dk", "dv", "db", "dg", "dh0", "dA", "dbias")
CASE_SPECS = {
    0: {"case_id": 0, "H": 4, "T": 256, "seed": 2026102836},
    1: {"case_id": 1, "H": 4, "T": 8192, "seed": 2026102837},
}


def _case_spec(input_data) -> dict[str, Any]:
    raw = input_data.kwargs.get("case_spec")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    spec = json.loads(raw) if isinstance(raw, str) else dict(raw)
    case_id = int(spec["case_id"])
    expected = CASE_SPECS[case_id]
    for name, value in expected.items():
        if int(spec[name]) != value:
            raise ValueError(f"frozen case {case_id} has invalid {name}")
    if int(spec.get("chunk_size", 32)) != 32:
        raise ValueError("the fused V2 executor only covers chunk_size=32")
    return {**spec, **expected, "chunk_size": 32}


def prepare_vectors(spec: dict[str, Any]) -> Path:
    work = Path(os.environ.get("KDA_FUSED_WORK", str(ROOT / "work")))
    case = work / f"case_{int(spec['case_id'])}"
    manifest = case / "manifest.json"
    if manifest.is_file() and os.environ.get("KDA_FUSED_REGENERATE") != "1":
        return case
    case.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-I",
        str(ROOT / "make_golden.py"),
        "--heads",
        str(int(spec["H"])),
        "--tokens",
        str(int(spec["T"])),
        "--chunk-size",
        "32",
        "--seed",
        str(int(spec["seed"])),
        "--lower-bound",
        "-5",
        "--input-std",
        "0.08",
        "--raw-g-center",
        "-1.0",
        "--output",
        str(case),
    ]
    with (case / "generate.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=True)
    return case


def _read_tensor(path: Path, shape, dtype: str):
    data = bytearray(path.read_bytes())
    if dtype == "float32":
        value = torch.frombuffer(data, dtype=torch.float32).clone()
    elif dtype == "bfloat16":
        value = torch.frombuffer(data, dtype=torch.uint16).clone().view(torch.bfloat16)
    else:
        raise ValueError(f"unsupported vector dtype {dtype}")
    return value.view(shape)


def _manifest(work: Path):
    return json.loads((work / "manifest.json").read_text())


def _input(work: Path, manifest, name: str):
    entry = manifest["inputs"][name]
    return _read_tensor(work / entry["file"], entry["shape"], entry["dtype"])


def _reference(work: Path, prefix: str, manifest):
    high = prefix == "golden_"
    token_dtype = torch.float64 if high else torch.bfloat16
    h, t = int(manifest["H"]), int(manifest["T"])
    outputs = []
    for name in ("dq", "dk", "dv", "db", "dg"):
        entry = manifest["golden"][name]
        value = _read_tensor(work / f"{prefix}{name}.float32.bin", entry["shape"], "float32")
        outputs.append(value.to(token_dtype))
    outputs.append(None)
    for name in ("dA", "dbias"):
        entry = manifest["golden"][name]
        outputs.append(_read_tensor(work / f"{prefix}{name}.float32.bin", entry["shape"], "float32"))
    return tuple(outputs)


def _finite_outputs(outputs):
    if len(outputs) != 8 or outputs[5] is not None:
        raise RuntimeError("backward output contract drift: expected eight slots and dh0=None")
    for name, value in zip(OUTPUT_NAMES, outputs):
        if value is None:
            if name not in {"dh0", "dbias"}:
                raise RuntimeError(f"missing required output {name}")
            continue
        probe = value.detach().cpu()
        if not torch.isfinite(probe.float()).all().item():
            raise FloatingPointError(f"non-finite output {name}")
    return tuple(outputs)


def run_npu(work: Path):
    manifest = _manifest(work)
    device = torch.device(f"npu:{int(os.environ.get('KDA_DEVICE_ID', '0'))}")
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import chunk_kda_bwd

    torch.npu.set_device(device)
    values = {name: _input(work, manifest, name) for name in (
        "q", "k", "v", "beta", "raw_g", "a_log", "dt_bias", "do", "gk",
        "aqk", "akk", "qg_scaled", "kg", "w", "v_new", "h")}

    def head_major(name):
        return values[name].unsqueeze(0).contiguous().to(device)

    def token_major(name):
        return values[name].unsqueeze(0).transpose(1, 2).contiguous().to(device)

    outputs = chunk_kda_bwd(
        head_major("q"), head_major("k"), head_major("v"), token_major("beta"),
        head_major("gk"), head_major("aqk"), head_major("akk"), head_major("w"),
        head_major("qg_scaled"), head_major("kg"), head_major("v_new"), head_major("h"),
        token_major("do"), float(manifest["scale"]),
        raw_g=token_major("raw_g"), A_log=values["a_log"].to(device),
        dt_bias=values["dt_bias"].to(device), initial_state=None, dht=None,
        cu_seqlens=None, chunk_indices=None, chunk_size=32, safe_gate=True,
        lower_bound=-5.0, use_gate_in_kernel=True, disable_recompute=True,
        use_exp2=True, state_v_first=False, implementation="optimized",
        q_rstd=None, k_rstd=None, layout="BNSD",
        use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, beta_eff=None)
    # The public gate gradients are token-major; ATK goldens are head-major.
    restored = list(outputs)
    restored[3] = outputs[3].transpose(1, 2).contiguous()
    restored[4] = outputs[4].transpose(1, 2).contiguous()
    return _finite_outputs(restored)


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
            self.work = None
            self.prepared_id = None

        def init_by_input_data(self, input_data: InputDataset):
            self.spec = _case_spec(input_data)
            self.prepared_id = int(self.spec["case_id"])
            self.work = prepare_vectors(self.spec)
            if self.device not in {"npu", "pyaclnn", "cpu"}:
                raise RuntimeError(f"unsupported ATK backend {self.device!r}")

        def __call__(self, input_data: InputDataset, with_output: bool = False):
            del with_output
            runtime_id = int(input_data.kwargs["case_id"])
            if self.work is None or self.prepared_id != runtime_id:
                self.init_by_input_data(input_data)
            if self.device in {"npu", "pyaclnn"}:
                return run_npu(self.work)
            high = bool(self.task_result.is_benchmark_task)
            print(f"DUAL_ROLE case={runtime_id} golden={high}", flush=True)
            return _finite_outputs(_reference(
                self.work, "golden_" if high else "benchmark_", _manifest(self.work)))
