# SPDX-License-Identifier: BSD-3-Clause
"""ATK supplies the actual floating tensors, including optional state and gate parameters."""

import json
import sys
from pathlib import Path

from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from flashgdn_cases import Case, DTYPES, step2_views, tensor_specs
from flashgdn_reference import flashgdn_cpu


def build_inputs(kwargs, device):
    raw = kwargs["case_spec"]
    case = Case(**(raw if isinstance(raw, dict) else json.loads(raw)))
    values = case.kwargs()
    for name, shape, dtype, _ in tensor_specs(case):
        value = kwargs[name]
        if value.device.type != device or tuple(value.shape) != shape:
            raise ValueError(f"{name}: expected {device} {shape}, got {value.device} {value.shape}")
        # ATK may promote the CPU benchmark. Restore the actual public input before FP64 math.
        if device == "cpu":
            value = value.to(DTYPES[dtype])
        elif value.dtype != DTYPES[dtype]:
            raise TypeError(f"{name}: expected {dtype}, got {value.dtype}")
        values[name] = value
    return step2_views(values) if case.step2 and device == "npu" else values


def run_cpu(values):
    return flashgdn_cpu(**values)


def run_npu(values):
    from fla_npu.ops.ascendc import npu_flashgdn_fwd

    return npu_flashgdn_fwd(**values)


@register("executor_flashgdn_fwd")
class FunctionApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        if self.device not in ("cpu", "npu"):
            raise RuntimeError(f"unsupported FlashGdnFwd node: {self.device}")
        values = build_inputs(input_data.kwargs, self.device)
        outputs = run_cpu(values) if self.device == "cpu" else run_npu(values)
        save = values["disable_recompute"]
        norm = values["use_qk_l2norm_in_kernel"]
        sigmoid = values["use_beta_sigmoid_in_kernel"]
        states = values["return_intermediate_states"]
        mask = (True, values["output_final_state"])
        if (not values["output_final_state"] or save or norm or sigmoid or states
                or values["state_v_first"] or values["use_gate_in_kernel"]
                or "initial_state" in values or values["chunk_size"] != 32):
            mask += (save, save, sigmoid, states, save, save, save and norm, save and norm)
        if not isinstance(outputs, tuple) or tuple(x is not None for x in outputs) != mask:
            raise RuntimeError(f"incorrect FlashGdnFwd return slots, expected {mask}")
        # No synchronize, D2H or extra NPU kernels in performance_device.
        return tuple(x for x in outputs if x is not None)
