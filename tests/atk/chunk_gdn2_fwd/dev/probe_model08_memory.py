"""Measure public KDA/GDN2 sow_08 allocation in separate processes.

Constant bounded inputs test executability and memory only, not precision.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd, npu_chunk_kda_fwd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("kda", "gdn2"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    dev = f"npu:{args.device}"
    shape = (16, 16384, 32, 128)
    q, k, v = [torch.full(shape, 0.01, dtype=torch.bfloat16, device=dev) for _ in range(3)]
    g = torch.full(shape, -2.0, dtype=torch.float32, device=dev)
    gate_shapes = [shape, shape] if args.operator == "gdn2" else [shape[:-1]]
    gates = [torch.full(s, 0.5, dtype=torch.float32, device=dev) for s in gate_shapes]
    kwargs = dict(scale=128**-0.5, chunk_size=64, layout="BSND", safe_gate=True,
                  lower_bound=-5.0, use_gate_in_kernel=True, state_v_first=True,
                  output_final_state=True, disable_recompute=False,
                  return_intermediate_states=False,
                  A_log=torch.full((32,), -1.0, dtype=torch.float32, device=dev),
                  dt_bias=torch.zeros((4096,), dtype=torch.float32, device=dev))
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    record = dict(operator=args.operator, shape=shape, device=args.device,
                  scope="allocation/executability only; constant inputs, not precision",
                  allocated_input_bytes=torch.npu.memory_allocated(),
                  free_total_bytes=torch.npu.mem_get_info())
    print(json.dumps(record), flush=True)
    try:
        fn = npu_chunk_kda_fwd if args.operator == "kda" else npu_chunk_gdn2_fwd
        outputs = fn(q, k, v, g, *gates, **kwargs)
        torch.npu.synchronize()
        record.update(executed=True, output_shapes=[None if x is None else list(x.shape) for x in outputs],
                      allocated_after_bytes=torch.npu.memory_allocated())
    except Exception as error:
        record.update(executed=False, error=str(error))
    record["peak_allocated_bytes"] = torch.npu.max_memory_allocated()
    args.output.write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
