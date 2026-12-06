"""Constrain ATK's public tensor descriptors and freeze the three acceptance suites."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise
    GENERATOR_REGISTRY = None


OP = "kda_recoverssm_commit_compact_fused"
HERE = Path(__file__).resolve().parent
REQUESTS = ("state_indices", "commit_lens", "final_state_indices", "boundary_state_indices",
            "boundary_recovery_lens")
STRIDED = ("initial_state", "conv_state", "correction", "kg", *REQUESTS)


if GENERATOR_REGISTRY is not None:
    @GENERATOR_REGISTRY.register("generator_kda_recoverssm_commit_compact_fused")
    class RecoverSsmGenerator(CaseGenerator):
        def after_case_config(self, case):
            index = self.index - 1
            state, conv, correction, k, g, *tail = case.inputs
            *requests, attr = tail
            layouts = self.config.inputs[-1].ranges.valid.values
            stride_count = len(STRIDED) * len(layouts)
            dtypes = self.config.inputs[0].dtypes.values
            # Each independent dtype bit selects the corresponding tiling specialization.
            modes = len(dtypes) ** 4
            matrix_end = stride_count + modes * len(layouts)
            if index < stride_count:
                layout = layouts[index // len(STRIDED)]
                view = STRIDED[index % len(STRIDED)]
                mode = 0
            elif index < matrix_end:
                layout = layouts[(index - stride_count) // modes]
                mode = (index - stride_count) % modes
                view = "all"
            else:
                layout = layouts[(index - matrix_end) % len(layouts)]
                mode = ((index - matrix_end) // len(layouts)) % modes
                view = "all"

            layers = len(state)
            blocks, heads, value_dim, key_dim = state[0].shape
            key_heads = heads
            if stride_count <= index < matrix_end and mode in (0, modes - 1):
                heads, key_heads = 2, 1
            # Sample capacity from YAML; reserve the first tail case per layout for S=0.
            capacities = self.config.inputs[2].shapes.dim_values[2].values
            tokens = capacities[index % len(capacities)] if index < matrix_end else correction[0].shape[2]
            if index < matrix_end and not tokens:
                tokens = capacities[0]
            if matrix_end <= index < matrix_end + len(layouts):
                tokens = 0
            channels, history = sorted(conv[0].shape[1:])
            history_axis = 2 if layout == "PCW" else 1
            widths = self.config.inputs[1].shapes.dim_values[history_axis].values
            history = min(w for w in widths if w >= max(tokens, history))
            conv_shape = [blocks, channels, history] if layout == "PCW" else [blocks, history, channels]
            for slot, shape, bit in ((0, [blocks, heads, value_dim, key_dim], 1),
                                     (1, conv_shape, 8), (2, [blocks, heads, tokens, value_dim], 2)):
                layer = case.inputs[slot][0]
                layer.shape = shape
                layer.dtype = dtypes[int(bool(mode & bit))]
                case.inputs[slot] = [deepcopy(layer) for _ in range(layers)]
            for item in (k, g):
                item.shape = [layers, blocks, key_heads, tokens, key_dim]
                item.dtype = dtypes[int(bool(mode & 4))]
            # Reserve two blocks per request. The executor adds each request's block base.
            batch = min(requests[0].shape[0], blocks // 2)
            length = tokens if index % 3 else min(1, tokens)
            dst = (index // 2) % 2
            boundary = 1 - dst if length and index % 3 else -1
            cut = (max(1, length // 2) if index % 2 else length) if boundary >= 0 else 0
            for item, value in zip(requests, (1, length, dst, boundary, cut)):
                item.shape = [batch]
                item.range_values = value
            attr.range_values = layout
            case.name = f"{layout.lower()}_{index:03d}_stride_{view}"
            case.id = index
            case.default_seed = 74 + index
            return case


def write_suite(folder, suffix, records):
    path = folder / f"atk_{OP}{suffix}.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def freeze(candidates, folder, input_dir):
    import numpy as np

    cases = json.loads(candidates.read_text(encoding="utf-8"))
    # ATK sorts by size and reassigns IDs when writing its candidate JSON.
    ordered = sorted(cases, key=lambda case: int(case["name"].split("_", 2)[1]))
    accuracy = ordered[:52]
    if [int(c["name"].split("_", 2)[1]) for c in accuracy] != list(range(52)):
        raise ValueError("Missing a targeted stride, dtype or empty-cache candidate")
    for index, case in enumerate(accuracy):
        case["id"] = index
    mss = deepcopy(accuracy[18:50])
    for index, case in enumerate(mss):
        case["id"] = index
        inputs = case["inputs"]
        mode = sum(1 << bit for bit, item in enumerate((inputs[0][0], inputs[2][0], inputs[3], inputs[1][0]))
                   if item["dtype"] == "bf16")
        if mode != index % 16 or inputs[-1]["range_values"] != ("PCW" if index < 16 else "PWC"):
            raise ValueError(f"Incomplete tiling-key matrix at {case['name']}")

    perf = []
    for index, layout in enumerate(("pcw", "pwc")):
        case = deepcopy(accuracy[0])
        case.update(id=index, name=f"model_{layout}")
        with np.load(input_dir / f"{layout}.npz", allow_pickle=False) as data:
            # The A2 fixture contains one shared payload; the model has 128 layers.
            for i, key in enumerate(("base", "conv", "correction")):
                layer = case["inputs"][i][0]
                values = data[key]
                low, high = float(values.min()), float(values.max())
                layer.update(shape=list(values.shape), dtype="fp32")
                case["inputs"][i] = [
                    {**layer, "range_values": [low + offset, high + offset]}
                    for offset in (j / 1024 if key == "base" else 0 for j in range(128))
                ]
            key_shape = [128, *data["kg"].shape[:3], data["kg"].shape[-1]]
            for half, item in enumerate(case["inputs"][3:5]):
                values = data["kg"][..., half, :]
                item.update(shape=key_shape, dtype="fp32", range_values=[float(values.min()), float(values.max())])
            for item, name in zip(case["inputs"][5:10], ("state_indices", "commit_lens", "final_indices",
                                                        "boundary_indices", "boundary_lens")):
                values = data[name]
                low, high = int(values.min()), int(values.max())
                item.update(shape=list(values.shape), range_values=low if low == high else [low, high])
        case["inputs"][-1]["range_values"] = layout.upper()
        perf.append(case)
    write_suite(folder, "", accuracy)
    write_suite(folder, "_mss", mss)
    write_suite(folder, "_perf", perf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, metavar="ATK_CANDIDATES")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--input-dir", type=Path, default=HERE.parents[2] / "fla/ops/ascendc/kda/recoverssm/benchmark_inputs")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze, args.output_dir, args.input_dir)
    counts = []
    for suite, suffix, expected in (("accuracy", "", 52), ("perf", "_perf", 2), ("mss", "_mss", 32)):
        path = args.output_dir / f"atk_{OP}{suffix}.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        if len(cases) != expected or len({c["name"] for c in cases}) != expected:
            raise ValueError(f"Invalid {suite} case count or duplicate case names")
        counts.append(f"{suite}={len(cases)}")
    if args.summary:
        print(" ".join(counts))
