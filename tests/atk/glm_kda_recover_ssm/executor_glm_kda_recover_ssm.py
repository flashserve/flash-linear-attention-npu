import sys
from pathlib import Path

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from glm_kda_recover_ssm import run

NAMES = "hidden in_weight decay_b gate_b conv_weight a_log dt_bias norm_weight out_weight conv_state checkpoint correction key_gate".split()


@register("executor_glm_kda_recover_ssm")
class FunctionApi(BaseApi):
    def init_by_input_data(self, input_data):
        kw = input_data.kwargs
        scenario = int(kw["scenario"])
        device = kw["hidden"].device
        b, _, q, _ = kw["correction"].shape
        t = kw["hidden"].shape[0]
        def idx(values):
            return torch.tensor(values, device=device, dtype=torch.int32)
        if scenario in (1, 2):
            kw["conv_state"] = kw["conv_state"].transpose(1, 2)
        kw["starts"] = idx([0, t] if b == 1 else [0, t-q, t])
        kw["pages"] = idx([1] if b == 1 else [1, 0 if scenario == 1 else 2])
        kw["accepted"] = idx([1]*b)
        kw["rows"] = kw["pending"] = None
        if scenario in (2, 3, 5):
            kw["accepted"] = None
            kw["rows"] = idx(list(reversed(range(b))))
            kw["pending"] = idx([min(3,q)] if b == 1 else [0, q])

    def __call__(self, input_data, with_output=False):
        kw = input_data.kwargs
        args = [kw[name] for name in NAMES]
        metadata = [kw[k] for k in ("starts", "pages", "accepted", "rows", "pending")]
        if self.device == "cpu":
            return run(*args, *metadata, -5., 1e-6)
        from fla_npu.ops.ascendc import npu_glm_kda_recover_ssm
        # ATK may repeat a sample with the same tensors. Give each correctness
        # run the original state. Model timing uses its preallocated state.
        if int(kw["scenario"]) not in (4, 5):
            args[9:13] = [buf.clone() for buf in args[9:13]]
        out = npu_glm_kda_recover_ssm(*args,*metadata[:2], conv_num_accepted=metadata[2],
            record_rows=metadata[3], pending=metadata[4], lower_bound=-5., norm_eps=1e-6)
        return out, *args[9:13]
