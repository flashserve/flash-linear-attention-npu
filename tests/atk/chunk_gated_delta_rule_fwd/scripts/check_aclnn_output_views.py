"""A5 Chunk64 ACLNN regression for caller-provided output views.

Run this file with an installed A5 wheel and an idle device visible as npu:0.
The public Python wrapper allocates its own outputs, so pass views to ACLNN directly.
"""
import ctypes as ct
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from aclnn_error_probe import _CallContext, runtime


def run(api, inputs, outputs, layout):
    ctx = _CallContext(api)
    size, executor = ct.c_uint64(), ct.c_void_p()
    ptr = ct.c_void_p
    plan = api.symbol("aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize")
    plan.argtypes = ([ptr] * 10 + [ct.c_char_p, ct.c_double, ct.c_int64] + [ct.c_bool] * 4
                     + [ptr] * 10 + [ct.POINTER(ct.c_uint64), ct.POINTER(ptr)])
    execute = api.symbol("aclnnChunkGatedDeltaRuleFwd")
    execute.argtypes = [ptr, ct.c_uint64, ptr, ptr]
    try:
        args = [ctx.tensor(x, name, acl_format_override=2) for name, x in inputs.items()]
        out = [ctx.tensor(x, name, acl_format_override=2) for name, x in outputs.items()]
        status = plan(*args, None, None, None, None, None, layout.encode(), 128 ** -0.5, 64,
                      False, True, False, False, *out, ct.byref(size), ct.byref(executor))
        if status:
            raise RuntimeError(f"GetWorkspaceSize failed ({status}): {api._recent_error_message()}")
        workspace = torch.empty(size.value, dtype=torch.uint8, device="npu")
        stream = torch.npu.current_stream()
        status = execute(workspace.data_ptr(), size, executor, stream.npu_stream)
        if status:
            raise RuntimeError(f"aclnnChunkGatedDeltaRuleFwd failed ({status}): {api._recent_error_message()}")
        stream.synchronize()
    finally:
        ctx.destroy()


def check_views(api, layout):
    t, hk, hv = 129, 2, 4
    bf, fp = torch.bfloat16, torch.float32
    q = (1, hk, t, 128) if layout == "BNSD" else (1, t, hk, 128)
    v = (1, hv, t, 128) if layout == "BNSD" else (1, t, hv, 128)
    gates = (1, t, hv)
    inputs = {name: torch.randn(shape, dtype=bf).npu()
              for name, shape in dict(q=q, k=q, v=v, g=gates, beta=gates).items()}
    inputs["g"] = (-0.1 * torch.rand(gates)).to(bf).npu()
    specs = {
        "o": ((1, t, hv, 128), bf), "finalState": ((1, hv, 128, 128), fp),
        "qHat": (q, bf), "kHat": (q, bf), "qRstd": ((1, hk, t), fp), "kRstd": ((1, hk, t), fp),
        "betaEff": (gates, fp), "gCumsum": (gates, fp), "a": ((1, hv, t, 64), bf),
        "h": ((1, 3, hv, 128, 128), bf),
    }
    ref = {name: torch.empty(shape, dtype=dtype, device="npu") for name, (shape, dtype) in specs.items()}
    run(api, inputs, ref, layout)
    for step in (1, 2):
        # O must stay contiguous to select the fused path. Guard both ends and every gap.
        outputs = {"o": torch.empty_like(ref["o"])}
        buffers = {}
        for name, x in list(ref.items())[1:]:
            buf = torch.full((x.numel() * step + 32,), -123, dtype=x.dtype, device="npu")
            buffers[name] = buf
            outputs[name] = buf[16:-16:step].view_as(x)
        run(api, inputs, outputs, layout)
        for name, x in ref.items():
            if name == "o":
                actual, expected = outputs[name].cpu(), x.cpu()
            else:
                actual = buffers[name].cpu()
                expected = torch.full_like(actual, -123)
                expected[16:-16:step] = x.cpu().flatten()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"{layout} {name} step={step}")
        print(f"PASS {layout} offset=16 step={step}")


if __name__ == "__main__":
    torch.manual_seed(1728)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_device(0)
    api = runtime()
    for layout in ("BNSD", "BSND"):
        check_views(api, layout)
