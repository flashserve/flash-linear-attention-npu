"""Legal pure-decay regression for BF16 per-chunk state rounding."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_fwd_h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    records = []
    for mode in ("g", "gk"):
        for state_v_first in (False, True):
            for use_exp2 in (False, True):
                hk = 4 if mode == "g" else 8
                k = torch.zeros((1, hk, 11264, 128), dtype=torch.bfloat16, device=device)
                w = torch.zeros((1, 8, 11264, 128), dtype=torch.bfloat16, device=device)
                u = torch.zeros_like(w)
                value = -1 / 512 if use_exp2 else -math.log(2) / 512
                shape = (1, 8, 11264) if mode == "g" else (1, 8, 11264, 128)
                gate = torch.full(shape, value, dtype=torch.float32, device=device)
                initial = torch.ones((1, 8, 128, 128), dtype=torch.bfloat16, device=device)
                h, v_new, final = chunk_fwd_h(
                    k, w, u, g=gate if mode == "g" else None,
                    gk=gate if mode == "gk" else None, initial_state=initial,
                    output_final_state=True, chunk_size=64, save_new_value=True,
                    use_exp2=use_exp2, state_v_first=state_v_first,
                )
                assert torch.equal(h, torch.ones_like(h)), (mode, state_v_first, use_exp2, "h")
                assert torch.equal(final, initial), (mode, state_v_first, use_exp2, "final")
                assert torch.count_nonzero(v_new).item() == 0
                record = dict(mode=mode, state_v_first=state_v_first, use_exp2=use_exp2,
                              h_exact_one=True, final_exact_one=True, v_new_exact_zero=True)
                records.append(record)
                print("PASS pure-decay", record, flush=True)
                del k, w, u, gate, initial, h, v_new, final
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
