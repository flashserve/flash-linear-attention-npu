"""ATK accuracy and determinism for the public A3 backward operator."""
import sys
from pathlib import Path

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from _ascendc_common_executor import _case_spec, _finite_tuple
from check_training_caches import golden, inputs, on_device, reference, reference_inputs


def make_caches(data, opts, saved):
    q, k, v = data[:3]
    source = [None if t is None else t.double() for t in
              (*data[:6], opts["initial_state"], opts["A_log"], opts["dt_bias"])]
    args, scale, cu = reference_inputs(source, opts)
    _, _, records = reference.chunk_forward(*args, scale=scale, cu_seqlens=cu)
    batch, time, heads, key = q.shape
    lengths = [time]*batch if cu is None else cu.diff().tolist()
    chunks = [(n+63)//64 for n in lengths]
    akw = q.new_zeros(batch,heads,time,64)
    aqw = torch.zeros_like(akw)
    result = dict(Akk=akw, Aqk=aqw)
    if saved:
        wy = torch.zeros_like(q.transpose(1,2))
        residual = torch.zeros_like(v.transpose(1,2))
        state = q.new_zeros(batch, sum(chunks) if cu is not None else chunks[0], heads, key, v.shape[-1])
        result.update(w_wy=wy, v_new=residual,
                      h=state.transpose(-1,-2) if opts["state_v_first"] else state)
    saved_records = []
    for r in records:
        seq, head, start = r["seq"], r["head"], r["start"]
        batch_index = seq if cu is None else 0
        offset = 0 if cu is None else int(cu[seq])
        n = r["stop"] - start
        dest = (batch_index, head, slice(offset+start, offset+start+n))
        akw[dest][:,:n] = r["A"]
        aqw[dest][:,:n] = r["Aqk"]
        if saved:
            wy[dest] = r["Y"]
            residual[dest] = r["R"]
            slot = start//64 + (0 if cu is None else sum(chunks[:seq]))
            state[batch_index,slot,head] = r["S"]
            saved_records.append((akw[dest][:,:n], aqw[dest][:,:n], wy[dest], residual[dest],
                                  state[batch_index,slot,head]))
    return result, saved_records


@register("executor_chunk_gdn2_bwd")
class FunctionApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        spec = _case_spec(input_data, "chunk_gdn2_bwd")
        if self.device == "cpu":
            # ATK workers can enter with inference mode enabled.
            with torch.inference_mode(False), torch.enable_grad():
                data, opts, dht = inputs(spec["profile"], spec["seed"])
                snapshots = make_caches(data, opts, True)[1] if spec["saved"] else None
                outputs = golden(data, opts, dht, snapshots)
            return _finite_tuple(outputs, golden=True)
        if self.device != "npu":
            raise ValueError(f"unsupported ATK backend {self.device}")
        data, opts, dht = inputs(spec["profile"], spec["seed"])
        from fla_npu.ops.ascendc import npu_chunk_gdn2_bwd
        caches, _ = make_caches(data, opts, spec["saved"])
        outputs = npu_chunk_gdn2_bwd(*(t.npu() for t in data), **on_device(opts),
            dht=None if dht is None else dht.npu(), **on_device(caches), disable_recompute=spec["saved"])
        return _finite_tuple(outputs)
