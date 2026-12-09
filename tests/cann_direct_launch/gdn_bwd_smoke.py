"""One direct GDN backward chain diagnostic; not public-entry ATK acceptance."""
import argparse
import ctypes
import json
from pathlib import Path

from smoke import Stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libraries", type=Path, required=True)
    parser.add_argument("--tiling", type=Path, required=True)
    parser.add_argument("--forward-data", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--finalize-stage", choices=("gdn_bwd_finalize_arch22", "gdn_bwd_finalize_arch35"),
                        default="gdn_bwd_finalize_arch35")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    torch.manual_seed(20260811)
    saved = torch.load(args.forward_data, weights_only=True)
    cpu_q, cpu_k, cpu_v = [saved[name].double().requires_grad_() for name in ("q", "k", "v")]
    cpu_g = saved["g"].double().requires_grad_()
    cpu_beta = saved["beta"].double().requires_grad_()
    d_o_cpu = torch.rand(cpu_v.shape).mul(2).sub(1).bfloat16()
    state = torch.zeros((128, 128), dtype=torch.float64)
    rows = []
    for token in range(64):
        state = state * cpu_g[0, token, 0].exp()
        key = cpu_k[0, 0, token]
        delta = (cpu_v[0, 0, token] - key @ state) * cpu_beta[0, token, 0]
        state = state + torch.outer(key, delta)
        rows.append((cpu_q[0, 0, token] @ state) * (128 ** -0.5))
    loss = (torch.stack(rows) * d_o_cpu.double()[0, 0]).sum()
    golden = torch.autograd.grad(loss, (cpu_q, cpu_k, cpu_v, cpu_beta, cpu_g))
    q, k, v = [saved[name].npu() for name in ("q", "k", "v")]
    g = saved["g"].transpose(1, 2).contiguous().cumsum(-1).npu()
    beta = saved["beta"].transpose(1, 2).float().contiguous().npu()
    a = saved["actual"][2].npu()
    d_o = d_o_cpu.npu()
    w, u, dv_local, v_new, dv2, dq, dk, dv = [
        torch.full_like(v, float("nan")) for _ in range(8)]
    h, dh = [torch.full((1, 1, 1, 128, 128), float("nan"), dtype=v.dtype,
                       device="npu") for _ in range(2)]
    dbeta, dg = [torch.full_like(beta, float("nan")) for _ in range(2)]
    definitions = [
        ("gdn_bwd_intra", [q,k,v,g,beta,a,d_o,None,None,w,u,dv_local]),
        ("fwd_h", [k,w,u,g,None,None,None,None,h,v_new,None]),
        ("bwd_dhu", [q,k,w,d_o,dv_local,g,None,None,None,None,None,dh,None,dv2]),
        (args.finalize_stage, [q,k,v,v_new,d_o,dv2,g,beta,h,dh,a,
                                    None,None,None,None,None,dq,dk,dv,dbeta,dg]),
    ]
    metadata = json.loads((args.tiling / "metadata.json").read_text())
    workspace = torch.empty(max(item["workspace_bytes"] for item in metadata),
                            dtype=torch.uint8, device="npu")
    keepalive = []
    torch.npu.synchronize()
    for (library_name, values), item in zip(definitions, metadata):
        payload = (args.tiling / (item["stage"] + ".bin")).read_bytes()
        if len(payload) != item["tiling_bytes"]:
            raise ValueError("Mismatched tiling bytes")
        tiling = torch.tensor(list(payload), dtype=torch.uint8).npu()
        addresses = (ctypes.c_void_p * len(values))(*[
            tensor.data_ptr() if tensor is not None else 0 for tensor in values])
        library = ctypes.CDLL(str((args.libraries / ("lib" + library_name + ".so")).resolve()))
        library.FlaDirectLaunchStage.argtypes = [ctypes.POINTER(Stage)]
        library.FlaDirectLaunchStage.restype = ctypes.c_int
        stage = Stage(ctypes.sizeof(Stage), item["block_dim"], item["tiling_key"],
                      len(values), 0, addresses, workspace.data_ptr(), tiling.data_ptr(),
                      torch.npu.current_stream().npu_stream)
        result = library.FlaDirectLaunchStage(ctypes.byref(stage))
        if result:
            raise RuntimeError(f"{library_name}: launcher status {result}, key={item['tiling_key']}")
        keepalive.append((library, tiling))
    torch.npu.synchronize()
    actual = [dq.cpu(), dk.cpu(), dv.cpu(), dbeta.cpu().transpose(1, 2), dg.cpu().transpose(1, 2)]
    report = {"kind": "development_diagnostic", "finalize_stage": args.finalize_stage,
              "workspace_bytes": workspace.numel(),
              "outputs": {}}
    for name, result, expected in zip(("dq","dk","dv","dbeta","dg"), actual, golden):
        result, expected = result.double(), expected.detach().double()
        error = (result - expected).abs()
        report["outputs"][name] = {"elements": result.numel(),
            "nonfinite": int((~result.isfinite()).sum()), "max_abs": float(error.max()),
            "mean_abs": float(error.mean()), "relative_l2": float(error.norm() / expected.norm())}
    torch.save({"actual": actual, "golden": golden, "d_o": d_o_cpu,
                "intermediate": {name: tensor.cpu() for name, tensor in (
                    ("w",w), ("u",u), ("dv_local",dv_local), ("h",h),
                    ("v_new",v_new), ("dh",dh), ("dv2",dv2))}}, args.report.with_suffix(".pt"))
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if any(item["nonfinite"] for item in report["outputs"].values()):
        raise AssertionError("Nonfinite or unwritten output")


if __name__ == "__main__":
    main()
