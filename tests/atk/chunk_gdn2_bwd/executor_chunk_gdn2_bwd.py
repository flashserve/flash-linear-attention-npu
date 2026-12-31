"""ATK accuracy and determinism for the public A3 and Ascend 950 backward operator."""
import sys
from pathlib import Path

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from _ascendc_common_executor import _case_spec, _finite_tuple
from check_training_caches import golden, inputs, make_caches, on_device


@register("executor_chunk_gdn2_bwd")
class FunctionApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        spec = _case_spec(input_data, "chunk_gdn2_bwd")
        if self.device == "cpu":
            # ATK workers can enter with inference mode enabled.
            with torch.inference_mode(False), torch.enable_grad():
                data, opts, dht = inputs(spec["profile"], spec["seed"])
                opts["chunk_size"] = spec["chunk_size"]
                snapshots = make_caches(data, opts, True)[1] if spec["saved"] else None
                outputs = golden(data, opts, dht, snapshots)
            return _finite_tuple(outputs, golden=True)
        if self.device != "npu":
            raise ValueError(f"unsupported ATK backend {self.device}")
        data, opts, dht = inputs(spec["profile"], spec["seed"])
        opts["chunk_size"] = spec["chunk_size"]
        from fla_npu.ops.ascendc import npu_chunk_gdn2_bwd
        caches, _ = make_caches(data, opts, spec["saved"])
        outputs = npu_chunk_gdn2_bwd(*(t.npu() for t in data), **on_device(opts),
            dht=None if dht is None else dht.npu(), **on_device(caches), disable_recompute=spec["saved"])
        return _finite_tuple(outputs)
