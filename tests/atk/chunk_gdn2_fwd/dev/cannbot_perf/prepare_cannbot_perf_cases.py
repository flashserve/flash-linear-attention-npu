"""Prepare a CANNBot ops-profiling directory from the retained 27-case table."""

import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[4]
    source_cases = repo / "tests/atk/chunk_gdn2_fwd/model_cases.json"
    cases_doc = json.loads(source_cases.read_text())
    cases = cases_doc["cases"]
    if len(cases) != 27:
        raise RuntimeError(f"expected 27 retained cases, got {len(cases)}")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("model.py", "model_new_ascendc.py"):
        shutil.copy2(here / name, out / name)
    shutil.copy2(source_cases, out / "model_cases.json")

    jsonl = []
    case_map = []
    for index, case in enumerate(cases):
        if case["mode"] == "varlen":
            shape = [int(case["total_tokens"]), int(case["head_num"]), 128]
        else:
            shape = [int(case["physical_batch_size"]), int(case["sequence_length"]),
                     int(case["head_num"]), 128]
        jsonl.append({"inputs": [{"type": "tensor", "shape": shape, "dtype": "bfloat16"}]})
        case_map.append({
            "case_index": index,
            "case_id": case["id"],
            "mode": case["mode"],
            "shape": shape,
            "dtype": "bfloat16",
            "K": 128,
            "V": 128,
            "head_num": int(case["head_num"]),
            "sequence_count": int(case["sequence_count"]),
            "total_tokens": int(case["total_tokens"]),
            "chunk_size": 64,
            "num_chunks_total": int(case["num_chunks_total"]),
        })
    (out / "gdn2_kda_perf_cases.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in jsonl))
    (out / "case_map.json").write_text(json.dumps({
        "source": "tests/atk/chunk_gdn2_fwd/model_cases.json",
        "case_count": len(case_map),
        "dtype": "bfloat16 (performance_dtypes from retained tensor_spec)",
        "K": 128,
        "V": 128,
        "chunk_size": 64,
        "cases": case_map,
    }, indent=2) + "\n")
    print(f"Prepared {len(cases)} cases in {out}")


if __name__ == "__main__":
    main()
