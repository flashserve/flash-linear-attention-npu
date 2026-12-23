"""Generate and freeze RecoverSSM TensorList coverage manifests."""
import argparse
import json
from itertools import product
from pathlib import Path

OP = "kda_recoverssm_commit_compact_fused"
HERE = Path(__file__).resolve().parent
KINDS = ("ordinary", "boundary", "empty")
KNOWN_SEEDS = (1729, 2718, 8191)
# Each profile is a separately identifiable branch or boundary.
PROFILES = {
    "pcw-short": dict(layout="PCW", slots=3),
    "pwc-short": dict(layout="PWC", slots=3),
    "pcw-boundary": dict(layout="PCW", slots=17, aligned=True),
    "pwc-boundary": dict(layout="PWC", slots=17, aligned=True),
    "pcw-empty": dict(layout="PCW", slots=0, aligned=True),
    "pwc-empty": dict(layout="PWC", slots=0, aligned=True),
    "dense-one": dict(layout="PCW", slots=1, strided=False, value_heads=1, key_heads=1, aligned=True),
    "dense-eight": dict(layout="PCW", slots=8, strided=False, aligned=True),
    "dense-nine": dict(layout="PCW", slots=9, strided=False, aligned=True),
    "dense-sixteen": dict(layout="PCW", slots=16, strided=False, aligned=True),
    "dense-seventeen": dict(layout="PCW", slots=17, strided=False, aligned=True),
    "dense-pwc": dict(layout="PWC", slots=8, strided=False, aligned=True),
    "wide-pcw": dict(layout="PCW", slots=9, channels=35, history_extra=150, aligned=True),
    "wide-pwc": dict(layout="PWC", slots=9, channels=35, history_extra=150, aligned=True),
    "odd-heads": dict(layout="PCW", slots=6, strided=False, value_heads=3, key_heads=1, aligned=True),
    "many-layers": dict(layout="PCW", slots=1, strided=False, value_heads=1, key_heads=1, layers=65),
}
NEGATIVES = ("empty-list", "layer-count", "state-width", "vector-length", "mixed-dtype", "key-dtype",
             "correction-dtype", "conv-dtype", "state-rank", "head-ratio", "missing-boundary", "vector-rank",
             "vector-dtype", "record-count", "history", "tail-state", "tail-correction", "tail-key",
             "tail-decay")


def candidate_name(index):
    variants = tuple(product(PROFILES, ("fp32", "bf16"), ("fp16", "bf16")))
    profile, state, conv = variants[index % len(variants)]
    group = index // len(variants)
    seed = KNOWN_SEEDS[group] if group < len(KNOWN_SEEDS) else 10000 + index
    return f"accuracy_{profile}_{state}_{conv}_{seed}", seed


def make_case(index, name, requests, seed=1729):
    return {
        "id": index, "default_seed": seed, "name": name,
        "aclnn_name": "aclnnInnerKdaRecoverssmCommitCompactFused",
        "version": "v2.1", "api": "pytorch", "api_type": f"executor_{OP}",
        "backward": False, "standard": {"acc": "mixed_tolerance_bm", "perf": "not_key", "mem": 1.1},
        "inputs": [{"name": "state_indices", "type": "tensor", "required": True,
                    "dtype": "int32", "shape": [requests], "range_values": 0, "backward": False}],
        "outputs": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path, help="200 candidates created by atk case")
    args = parser.parse_args()
    records = json.loads(args.freeze.read_text(encoding="utf-8"))
    if len(records) != 200:
        parser.error(f"expected 200 candidates, got {len(records)}")
    by_name = {case["name"]: case for case in records}
    if len(by_name) != len(records):
        parser.error("duplicate candidate names")
    formal = []
    for index in range(len(PROFILES) * 4 * len(KNOWN_SEEDS)):
        name, seed = candidate_name(index)
        if name not in by_name or by_name[name]["default_seed"] != seed:
            parser.error(f"candidate missing or has wrong seed: {name}")
        formal.append(make_case(len(formal), name, 5, seed))
    for negative, seed in product(NEGATIVES, KNOWN_SEEDS):
        formal.append(make_case(len(formal), f"negative_{negative}_fp32_bf16_{seed}", 5, seed))
    path = HERE / f"atk_{OP}.json"
    path.write_text(json.dumps(formal, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Frozen {len(formal)} precision cases in {path}")


if __name__ == "__main__":
    main()
else:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY

    @GENERATOR_REGISTRY.register("generator_kda_recoverssm_commit_compact_fused")
    class TensorListCaseGenerator(CaseGenerator):
        def after_case_config(self, case_config):
            index = max(int(self.index) - 1, 0)
            case_config.name, case_config.default_seed = candidate_name(index)
            return case_config
