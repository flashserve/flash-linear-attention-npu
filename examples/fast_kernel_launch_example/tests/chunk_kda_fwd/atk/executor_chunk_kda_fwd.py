# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""ATK adapter: original ACLNN reference and exact native-launch comparison."""
import json
import os
import sys
from pathlib import Path

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_chunk_kda_fwd import Case, calls, compare  # noqa: E402


@register("executor_chunk_kda_fwd_native")
class ChunkKdaFwdNativeApi(BaseApi):
    def init_by_input_data(self, input_data):
        spec = json.loads(str(input_data.kwargs["case_spec"]))
        options = spec.pop("options", {})
        for name in ("gate_dtype", "beta_dtype"):
            spec[name] = {"bf16": torch.bfloat16, "fp32": torch.float32}[spec.get(name, "fp32")]
        reference, self.direct = calls(Case(**spec), **options)
        self.golden = None
        # Memory/performance tasks exercise only the DUT. The accuracy task
        # independently validates the same inputs against the ACLNN node.
        if self.device != "cpu" and os.environ.get("KDA_FWD_DUT_ONLY") == "1":
            return
        expected = reference()
        observed = self.direct()
        torch.npu.synchronize()
        # Accuracy and determinism setup checks all 12 slots exactly.
        compare(expected, observed)
        self.golden = tuple(value.cpu() for value in expected if isinstance(value, torch.Tensor)) if self.device == "cpu" else None

    def __call__(self, input_data, with_output=False):
        if self.device == "cpu":
            # The requested reference is ACLNN on NPU, transferred for ATK comparison.
            return self.golden
        observed = self.direct()
        repetitions = int(os.environ.get("KDA_FWD_DC_REPETITIONS", "1"))
        for iteration in range(1, repetitions):
            repeated = self.direct()
            assert len(observed) == len(repeated)
            for index, (first, current) in enumerate(zip(observed, repeated)):
                if first is None:
                    assert current is None, f"repeat {iteration}: output[{index}] optionality"
                    continue
                assert first.shape == current.shape and first.dtype == current.dtype
                # Compare every returned tensor byte on device.
                assert torch.equal(first.view(torch.uint8), current.view(torch.uint8)), \
                    f"repeat {iteration}: output[{index}] differs bitwise"
        if repetitions > 1:
            print(f"KDA_FWD_DC_REPEATS_PASSED {repetitions}", flush=True)
        return tuple(value for value in observed if isinstance(value, torch.Tensor))
