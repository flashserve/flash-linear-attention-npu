"""One development device smoke. This does not run ATK or establish accuracy."""
import argparse
import ctypes
import json
from pathlib import Path


class Stage(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("block_dim", ctypes.c_uint32),
        ("tiling_key", ctypes.c_uint64), ("argument_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32), ("arguments", ctypes.POINTER(ctypes.c_void_p)),
        ("workspace", ctypes.c_void_p), ("tiling", ctypes.c_void_p), ("stream", ctypes.c_void_p),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--tiling", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    if (metadata["case"], metadata["beta"], metadata["g"]) != (
            "dense_b1_t64_h1_k128", "fp32", "fp32"):
        parser.error("This fixture only implements the documented dense FP32 beta/g smoke")
    tiling_bytes = args.tiling.read_bytes()
    if len(tiling_bytes) != metadata["tiling_bytes"] or metadata["tiling_key"] != 2:
        parser.error("Tiling payload does not match smoke metadata/key=2")

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    torch.manual_seed(20260810)
    shape = (1, 64, 1, 128)
    q, k, v = [torch.rand(shape).mul(0.2).sub(0.1).to(torch.bfloat16).npu() for _ in range(3)]
    g = torch.full(shape, -0.01, device="npu")
    beta = torch.full((1, 64, 1), 0.5, device="npu")
    o = torch.full_like(v, float("nan"))
    aqk = torch.full((1, 1, 64, 64), float("nan"), dtype=torch.bfloat16, device="npu")
    akk = torch.full_like(aqk, float("nan"))
    workspace = torch.empty(metadata["workspace_bytes"], dtype=torch.uint8, device="npu")
    tiling = torch.tensor(list(tiling_bytes), dtype=torch.uint8).npu()
    values = [q, k, v, g, beta, None, None, None, None, None, o, None, None, aqk, akk,
              None, None, None, None, None, None, None, None]
    addresses = (ctypes.c_void_p * len(values))(*[x.data_ptr() if x is not None else 0 for x in values])
    library = ctypes.CDLL(str(args.library.resolve()))
    library.FlaDirectLaunchStage.argtypes = [ctypes.POINTER(Stage)]
    library.FlaDirectLaunchStage.restype = ctypes.c_int
    torch.npu.synchronize()
    stage = Stage(ctypes.sizeof(Stage), metadata["block_dim"], metadata["tiling_key"],
                  len(values), 0, addresses, workspace.data_ptr(), tiling.data_ptr(),
                  torch.npu.current_stream().npu_stream)
    status = library.FlaDirectLaunchStage(ctypes.byref(stage))
    if status != 0:
        raise RuntimeError(f"Direct launcher rejected fixture: status={status}")
    torch.npu.synchronize()
    finite = {name: bool(t.isfinite().all()) for name, t in (("o", o), ("aqk", aqk), ("akk", akk))}
    print(json.dumps({"kind": "development_smoke", "finite": finite,
                      "workspace_bytes": workspace.numel(), "o_max": float(o.abs().max())}), flush=True)
    if args.save:
        torch.save({name: t.cpu() for name, t in dict(q=q, k=k, v=v, g=g, beta=beta,
                                                     o=o, aqk=aqk, akk=akk).items()}, args.save)
    if not all(finite.values()):
        raise AssertionError("Nonfinite or unwritten output in development smoke")


if __name__ == "__main__":
    main()
