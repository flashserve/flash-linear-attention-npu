# SPDX-License-Identifier: BSD-3-Clause
"""ATK supplies the actual floating tensors, including optional state and gate parameters."""

import sys
from pathlib import Path

from atk.case_generator.utils.enums import TorchDtype
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from flashgdn_cases import step2_views
from flashgdn_reference import flashgdn_cpu


def build_inputs(kwargs, device, tensor_specs):
    # Named attrs, including integer lists and explicit None, already have their public values.
    values = dict(kwargs)
    for name, shape, dtype in tensor_specs:
        value = values[name]
        if value.device.type != device or tuple(value.shape) != shape:
            raise ValueError(f"{name}: expected {device} {shape}, got {value.device} {value.shape}")
        # Undo ATK's CPU promotion before the independent FP64 recurrence.
        if device == "cpu":
            values[name] = value.to(dtype)
        elif value.dtype != dtype:
            raise TypeError(f"{name}: expected {dtype}, got {value.dtype}")
    return values


def run_cpu(values):
    return flashgdn_cpu(**values)


def run_npu(values):
    from fla_npu.ops.ascendc import npu_flashgdn_fwd

    return npu_flashgdn_fwd(**values)


@register("executor_flashgdn_fwd")
class FunctionApi(BaseApi):
    def __init__(self, task_result):
        super().__init__(task_result)
        self.tensor_specs = tuple(
            (item.name, tuple(item.shape), TorchDtype.get(item.dtype))
            for item in task_result.case_config.inputs
            if not isinstance(item, list) and item.type == "tensor"
        )

    def _device_inputs(self, values):
        return values

    def __call__(self, input_data, with_output=False):
        if self.device not in ("cpu", "npu"):
            raise RuntimeError(f"unsupported FlashGdnFwd node: {self.device}")
        values = build_inputs(input_data.kwargs, self.device, self.tensor_specs)
        outputs = run_cpu(values) if self.device == "cpu" else run_npu(self._device_inputs(values))
        save = values["disable_recompute"]
        norm = values["use_qk_l2norm_in_kernel"]
        sigmoid = values["use_beta_sigmoid_in_kernel"]
        states = values["return_intermediate_states"]
        mask = (True, values["output_final_state"], save, save, sigmoid, states,
                save, save, save and norm, save and norm)
        if not isinstance(outputs, tuple) or tuple(x is not None for x in outputs) != mask:
            raise RuntimeError(f"incorrect FlashGdnFwd return slots, expected {mask}")
        # No synchronize, D2H or extra NPU kernels in performance_device.
        return tuple(x for x in outputs if x is not None) if with_output else None


@register("executor_flashgdn_fwd_step2")
class Step2FunctionApi(FunctionApi):
    def _device_inputs(self, values):
        # Build views after H2D; transferring non-contiguous host views can densify them.
        return step2_views(values)
