"""Saved-cache KDA backward direct diagnostic, not public-entry ATK acceptance."""
import argparse
import ctypes
import json
from pathlib import Path
import sys

from smoke import Stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--gate-post-library", type=Path)
    parser.add_argument("--tiling", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401

    # Reuse the unmodified independent recurrent/autograd oracle and cache
    # builder already used for development of the published backward interface.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atk/chunk_kda_bwd/scripts"))
    from bwd_reference import build_case

    torch.set_num_threads(1)
    config = argparse.Namespace(batch=1, heads=1, tokens=64, seed=20260812,
        beta_dtype="float32", raw_dtype="float32", no_bias=False, rstd=False,
        scale=128 ** -0.5, lower_bound=-0.1, cu_seqlens=None)
    data, caches, golden = build_case(config)
    torch.npu.set_device(args.device)
    # The kernel consumes head-major tensors, including d_o/raw_g/beta after
    # the L2 conversions. The public Python contract performs these conversions.
    tensors = {name: value.transpose(1, 2).contiguous().npu()
               for name, value in data.items()
               if name in ("q", "k", "v", "beta", "d_o", "raw_g")}
    tensors.update({name: value.npu() for name, value in caches.items()})
    tensors.update({name: data[name].npu() for name in ("A_log", "dt_bias")})
    names = ("q","k","v","beta","gk","Aqk","Akk","w","qg","kg",
             "v_new","h","d_o","raw_g","A_log","dt_bias")
    outputs = {name: torch.full_like(tensors[source], float("nan"), dtype=dtype)
               for name, source, dtype in (
                   ("dq","q",torch.float32), ("dk","k",torch.float32),
                   ("dv","v",torch.bfloat16), ("db","beta",torch.float32),
                   ("dg","raw_g",torch.float32), ("dA","A_log",torch.float32),
                   ("dbias","dt_bias",torch.float32))}
    values = [tensors[name] for name in names] + [None, None] + list(outputs.values())
    metadata = json.loads((args.tiling / "metadata.json").read_text())
    if metadata.get("gate_post", False) != bool(args.gate_post_library):
        raise ValueError("Gate-post library and production tiling must select the same chain")
    payload = (args.tiling / "tiling.bin").read_bytes()
    if len(payload) != metadata["tiling_bytes"]:
        raise ValueError("Mismatched tiling bytes")
    tiling = torch.tensor(list(payload), dtype=torch.uint8).npu()
    workspace = torch.empty(metadata["workspace_bytes"], dtype=torch.uint8, device="npu")
    addresses = (ctypes.c_void_p * len(values))(*[
        value.data_ptr() if value is not None else 0 for value in values])
    library = ctypes.CDLL(str(args.library.resolve()))
    library.FlaDirectLaunchStage.argtypes = [ctypes.POINTER(Stage)]
    library.FlaDirectLaunchStage.restype = ctypes.c_int
    torch.npu.synchronize()
    stage = Stage(ctypes.sizeof(Stage), metadata["block_dim"], metadata["tiling_key"],
                  len(values), 0, addresses, workspace.data_ptr(), tiling.data_ptr(),
                  torch.npu.current_stream().npu_stream)
    result = library.FlaDirectLaunchStage(ctypes.byref(stage))
    if result:
        raise RuntimeError(f"Launcher status {result}")
    if args.gate_post_library:
        post_metadata = json.loads((args.tiling / "gate-post.json").read_text())
        post_payload = (args.tiling / "gate-post.bin").read_bytes()
        if len(post_payload) != post_metadata["tiling_bytes"]:
            raise ValueError("Mismatched gate-post tiling bytes")
        post_tiling = torch.tensor(list(post_payload), dtype=torch.uint8).npu()
        post_workspace = torch.empty(post_metadata["workspace_bytes"], dtype=torch.uint8, device="npu")
        post_values = [outputs["dg"], tensors["raw_g"], tensors["A_log"], tensors["dt_bias"],
                       None, None, outputs["dg"], outputs["dA"], outputs["dbias"]]
        post_addresses = (ctypes.c_void_p * len(post_values))(*[
            value.data_ptr() if value is not None else 0 for value in post_values])
        post_library = ctypes.CDLL(str(args.gate_post_library.resolve()))
        post_library.FlaDirectLaunchStage.argtypes = [ctypes.POINTER(Stage)]
        post_library.FlaDirectLaunchStage.restype = ctypes.c_int
        post_stage = Stage(ctypes.sizeof(Stage), post_metadata["block_dim"], post_metadata["tiling_key"],
                           len(post_values), 0, post_addresses, post_workspace.data_ptr(),
                           post_tiling.data_ptr(), torch.npu.current_stream().npu_stream)
        result = post_library.FlaDirectLaunchStage(ctypes.byref(post_stage))
        if result:
            raise RuntimeError(f"Gate-post launcher status {result}")
    torch.npu.synchronize()
    actual = {name: value.cpu() for name, value in outputs.items()}
    report = {"kind": "development_diagnostic", "metadata": metadata, "outputs": {}}
    for name, value in actual.items():
        expected = golden[name]
        if name in ("dq", "dk", "dv", "db", "dg"):
            expected = expected.transpose(1, 2)
        difference = value.double() - expected.double()
        report["outputs"][name] = {"elements": value.numel(),
            "nonfinite": int((~value.isfinite()).sum()),
            "max_abs": float(difference.abs().max()),
            "mean_abs": float(difference.abs().mean()),
            "relative_l2": float(difference.norm() / expected.norm())}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"config": vars(config), "inputs": data, "caches": caches,
                "actual": actual, "golden": golden}, args.report.with_suffix(".pt"))
    print(json.dumps(report), flush=True)
    if any(value["nonfinite"] for value in report["outputs"].values()):
        raise AssertionError("Nonfinite or unwritten output")


if __name__ == "__main__":
    main()
