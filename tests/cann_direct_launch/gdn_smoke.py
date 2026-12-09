"""GDN development diagnostic; not public-entry ATK acceptance."""
import argparse
import ctypes
import json
from pathlib import Path
import sys

from smoke import Stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--tiling", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atk/chunk_gated_delta_rule_fwd"))
    from gdn_reference import GdnCase, run_golden_reference

    metadata = json.loads(args.metadata.read_text())
    key_heads, value_heads = metadata.get("key_heads", 1), metadata.get("value_heads", 1)
    if key_heads <= 0 or value_heads <= 0 or value_heads % key_heads or value_heads // key_heads > 16:
        raise ValueError("Diagnostic expects an integer HV/HK in [1,16]")
    payload = args.tiling.read_bytes()
    if len(payload) != metadata["tiling_bytes"] or metadata["tiling_key"] != 1:
        raise ValueError("Smoke expects the GDN V128 key=1 record")
    torch.npu.set_device(args.device)
    torch.manual_seed(20260810)
    q, k, v = [torch.rand(1, heads, 64, 128).mul(0.1).sub(0.05).bfloat16()
               for heads in (key_heads, key_heads, value_heads)]
    g = torch.rand(1, 64, value_heads).mul(2).sub(1)
    beta = torch.rand(1, 64, value_heads).mul(2).sub(1).bfloat16()
    case = GdnCase(1, key_heads, value_heads, 64, 128, 128, 64, 128 ** -0.5, "dense")
    reference = run_golden_reference(q, k, v, g, beta, case, torch.bfloat16)
    inputs = [q.npu(), k.npu(), v.npu(), beta.transpose(1, 2).float().contiguous().npu(),
              torch.empty(1, value_heads, 64, 64, dtype=torch.bfloat16, device="npu"),
              g.transpose(1, 2).contiguous().npu()]
    output = torch.full_like(inputs[2], float("nan"))
    cumsum = torch.full((1, 64, value_heads), float("nan"), device="npu")
    a = torch.full((1, value_heads, 64, 64), float("nan"), dtype=torch.bfloat16, device="npu")
    values = inputs + [None] * 4 + [output, None, cumsum, a] + [None] * 6
    addresses = (ctypes.c_void_p * len(values))(*[x.data_ptr() if x is not None else 0 for x in values])
    workspace = torch.empty(metadata["workspace_bytes"], dtype=torch.uint8, device="npu")
    tiling = torch.tensor(list(payload), dtype=torch.uint8).npu()
    library = ctypes.CDLL(str(args.library.resolve()))
    library.FlaDirectLaunchStage.argtypes = [ctypes.POINTER(Stage)]
    library.FlaDirectLaunchStage.restype = ctypes.c_int
    torch.npu.synchronize()
    stage = Stage(ctypes.sizeof(Stage), metadata["block_dim"], metadata["tiling_key"],
                  len(values), 0, addresses, workspace.data_ptr(), tiling.data_ptr(),
                  torch.npu.current_stream().npu_stream)
    status = library.FlaDirectLaunchStage(ctypes.byref(stage))
    if status:
        raise RuntimeError(f"Direct stage rejected fixture: {status}")
    torch.npu.synchronize()
    report = {"kind": "development_diagnostic", "key_heads": key_heads, "value_heads": value_heads,
              "workspace_bytes": workspace.numel(), "outputs": {}}
    for name, actual, expected in zip(("o", "g_cumsum", "A"), (output, cumsum, a), reference):
        actual, expected = actual.cpu().double(), expected.double()
        error = (actual - expected).abs()
        report["outputs"][name] = {"elements": actual.numel(),
            "nonfinite": int((~actual.isfinite()).sum()), "max_abs": float(error.max()),
            "mean_abs": float(error.mean()), "relative_l2": float(error.norm() / expected.norm()),
            "actual_l2": float(actual.norm()), "reference_l2": float(expected.norm()),
            "projection": float((actual * expected).sum() / expected.square().sum())}
    intermediate = {}
    for base in (0, 16 * 1024 * 1024):
        for name, count in (("w", 8192), ("u", 8192), ("h", 16384), ("v_new", 8192)):
            offset = base + metadata[f"{name}_offset"]
            count *= value_heads
            intermediate[f"{base}_{name}"] = workspace[offset:offset + count * 2].view(
                torch.bfloat16).cpu()
    torch.save({"q": q, "k": k, "v": v, "g": g, "beta": beta,
                "actual": [output.cpu(), cumsum.cpu(), a.cpu()], "reference": reference},
               args.report.with_suffix(".pt"))
    torch.save(intermediate, args.report.with_name("intermediate.pt"))
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if any(item["nonfinite"] for item in report["outputs"].values()):
        raise AssertionError("Nonfinite or unwritten output")


if __name__ == "__main__":
    main()
