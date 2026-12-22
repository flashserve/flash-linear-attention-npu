# SPDX-License-Identifier: BSD-3-Clause
"""ATK executor for the VdnForward Stable ABI and its independent CPU oracle."""

import json
import sys
from pathlib import Path

import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from _ascendc_common_executor import _finite_tuple, _orig_dtype, _to_python
from vdn_forward_cpu import vdn_forward_golden


def run_npu(inputs):
    from fla_npu.ops.ascendc import npu_vdn_forward

    return npu_vdn_forward(**inputs)


def run_cpu(inputs):
    return vdn_forward_golden(**inputs)


@register("executor_vdn_forward")
class FunctionApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)
        self.inputs = None
        self.dtypes = {
            item.name: _orig_dtype(str(item.dtype).lower().split(".")[-1])
            for item in task_result.case_config.inputs
            if item.shape
        }

    def init_by_input_data(self, input_data: InputDataset):
        # Restore the ABI dtype before running the golden. Pack Q/K/V once
        # outside the measured call, keeping the logical layout [F,H,S,D].
        values = input_data.kwargs
        inputs = {}
        for name, dtype in self.dtypes.items():
            value = values[name].to(dtype)
            if name in ("q", "k", "v"):
                value = value.transpose(1, 2).contiguous().transpose(1, 2)
            inputs[name] = value
        for name in ("grid_h", "grid_w", "frame_tile"):
            inputs[name] = int(_to_python(values[name]))
        bounds = _to_python(values["bounds"])
        if isinstance(bounds, str):
            bounds = json.loads(bounds)
        inputs["bounds"] = torch.tensor(bounds, dtype=torch.int64, device=inputs["q"].device)
        self.inputs = inputs

    @torch.inference_mode()
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.inputs is None:
            self.init_by_input_data(input_data)
        if self.device == "cpu":
            result = run_cpu(self.inputs)
        elif self.device == "npu":
            result = run_npu(self.inputs)
        else:
            raise ValueError(f"Unsupported VdnForward backend {self.device}")
        if result.shape != self.inputs["q"].shape or result.dtype != torch.bfloat16:
            raise ValueError("VdnForward must return BF16 [F,H,S,128]")
        if with_output:
            return _finite_tuple(result, golden=self.device == "cpu")
        return None
