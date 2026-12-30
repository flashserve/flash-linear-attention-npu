"""Dispatch the NPU DUT and both CPU references using each suite's tested output ABI."""

import json
import os
import sys
from functools import partial
from pathlib import Path

import torch
from atk.tasks.api_execute import register

suite = json.loads(os.environ["FLA_ATK_SUITE"])
op = suite["op"]
reference_root = Path(__file__).resolve().parent / "cases"
sys.path.insert(0, str(reference_root.parent))
from cpu_dispatch import cpu_outputs, finalize_inputs, load_reference, recurrent_spec, tensors

reference, executor_base = load_reference(reference_root, suite)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ci"))
from cpu_reference_cache import input_digest, reference as cached_reference

key_file = os.getenv("FLA_ATK_CPU_KEYS")
cpu_keys = {(i, n): key for i, n, key in json.loads(Path(key_file).read_bytes())} if key_file else {}


@register("fla_smoke")
class Smoke(executor_base):
    def dut_outputs(self, input_data):
        if op == "recurrent_gated_delta_rule":
            outputs = reference.run_npu(recurrent_spec(self.task_result.case_config), input_data)
        elif op == "chunk_kda_fwd_finalize":
            outputs = reference.run_npu(finalize_inputs(reference, input_data))
        else:
            outputs = super().__call__(input_data, True)
        return tensors(outputs)

    def __call__(self, input_data, with_output=False):
        cpu = self.device == "cpu"
        high = cpu and bool(self.task_result.is_benchmark_task)
        case = self.task_result.case_config
        hit = False
        if cpu:
            compute = partial(cpu_outputs, op, reference, case, input_data, high, super().__call__)
            if cpu_keys:
                key = [cpu_keys[case.id, case.name], high, input_digest(input_data.kwargs)]
                result, hit = cached_reference(key, compute)
            else:
                result = compute()
        else:
            result = self.dut_outputs(input_data)
        if not result or any(not torch.isfinite(t).all().item() for t in result):
            raise RuntimeError("nonfinite or empty output")
        if high and suite.get("require_fp64_golden", False):
            if any(t.is_floating_point() and t.dtype != torch.float64 for t in result):
                raise RuntimeError(f"{op}: the FP64 benchmark returned a reduced-precision tensor")
        role = "high" if high else "low" if cpu else "dut"
        if any(t.device.type != ("cpu" if cpu else "npu") for t in result):
            raise RuntimeError("wrong device")
        if not cpu:
            torch.npu.synchronize()
        with open(os.environ["FLA_ATK_TRACE"] + "." + role, "a") as file:
            file.write(
                json.dumps(
                    [
                        case.id,
                        case.name,
                        [[list(t.shape), str(t.dtype)] for t in result],
                    ]
                )
                + "\n"
            )
        if cpu:
            with open(os.environ["FLA_ATK_TRACE"] + ".cpu-cache", "a") as log:
                log.write(json.dumps([case.id, case.name, role, hit]) + "\n")
        if suite["output"] == "native":
            return result
        return tuple(t.double() if high else t.float() for t in result)
