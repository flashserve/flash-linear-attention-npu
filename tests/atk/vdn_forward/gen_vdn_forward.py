# SPDX-License-Identifier: BSD-3-Clause
"""Build VdnForward ATK cases from public inputs and attributes."""

import json
from pathlib import Path

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.configs.case_config import CaseConfig


OP_NAME = "vdn_forward"
SEEDS = (431, 714, 1593)

# Frames, heads, grid height and width, text length, convolution, frame tile.
ACCURACY = (
    (3, 2, 1, 1, 0, False, 0),
    (5, 3, 3, 5, 17, False, 2),
    (7, 2, 3, 5, 0, True, 4),
    (5, 3, 27, 15, 31, True, 0),
    (3, 2, 27, 30, 1, True, 0),
    (3, 2, 54, 30, 7, True, 0),
    (3, 2, 1, 7793, 3, True, 0),
    (3, 1, 3, 5, 4097, False, 0),
)
PERFORMANCE = tuple(
    (f, h, height, width, length, True, 0)
    for f, h, length in ((85, 7, 3797), (87, 7, 3799), (85, 14, 257), (87, 14, 257))
    for height, width in ((27, 15), (27, 30), (54, 30))
)
MSS = (ACCURACY[0], ACCURACY[2], ACCURACY[3], ACCURACY[6])


def _case(index, spec, seed, hidden):
    f, h, height, width, length, conv, tile = spec
    s, channels = height * width, h * 128
    inputs = []

    def tensor(name, shape, span, dtype="bf16"):
        inputs.append(dict(name=name, type="tensor", required=True, dtype=dtype,
                           shape=shape, range_values=span, backward=False))

    def attr(name, value, dtype="int"):
        inputs.append(dict(name=name, type="attr", required=True, dtype=dtype,
                           shape=None, range_values=value, backward=False))

    tensor("q", [f, h, s, 128], [-0.15, 0.15])
    tensor("k", [f, h, s, 128], [-0.15, 0.15])
    tensor("v", [f, h, s, 128], [-1.0, 1.0])
    tensor("beta", [f, h, s], [0.05, 0.95])
    # Preserve valid inclusive windows instead of drawing independent endpoints.
    attr("bounds", json.dumps([[i, i] for i in range(f)]), "non_param")
    tensor("frame_mean", [f, hidden], [-1.0, 1.0], "fp32")
    tensor("down_weight", [128, hidden], [-0.025, 0.025])
    tensor("up_weight", [channels, 128], [-0.14, 0.14])
    tensor("dt_bias", [channels], [-5.0, -3.0], "fp32")
    tensor("a_log", [h], [-1.0, 1.0], "fp32")
    if length:
        tensor("text_k", [length, h, 128], [-1.0, 1.0])
        tensor("text_v", [length, h, 128], [-1.0, 1.0])
        tensor("text_beta", [h, length], [0.05, 0.95])
    if conv:
        for name in ("k", "v"):
            tensor(f"{name}_spatial", [channels, 1, 5, 5], [-0.35, 0.35])
            tensor(f"{name}_temporal", [channels, 5], [-0.7, 0.7])
    attr("grid_h", height)
    attr("grid_w", width)
    attr("frame_tile", tile)
    return dict(
        id=index, default_seed=seed, name=f"{OP_NAME}_{index:03d}_f{f}_h{h}_s{s}_l{length}_seed{seed}",
        api="pytorch", api_type=f"executor_{OP_NAME}", version="v2.1", inputs=inputs, save_name=OP_NAME,
        standard=dict(acc="mixed_tolerance_bm", perf="not_key", mem=1.1),
    )


def payloads(specs, seeds, hidden=128):
    pairs = ((spec, seed) for spec in specs for seed in seeds)
    return [_case(i, spec, seed, hidden) for i, (spec, seed) in enumerate(pairs)]


@GENERATOR_REGISTRY.register("generator_vdn_forward")
class Generator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)
        self.cases = payloads(ACCURACY, SEEDS)
        self.length = len(self.cases)
        self.index = 0

    def generate(self) -> CaseConfig:
        case = CaseConfig(**self.cases[self.index])
        self.index += 1
        return case


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for suffix, cases in (
        ("", payloads(ACCURACY, SEEDS)),
        ("_perf", payloads(PERFORMANCE, (1593,), 5376)),
        ("_mss", payloads(MSS, (431,))),
    ):
        for case in cases:
            CaseConfig(**case)
        data = ",\n".join("  " + json.dumps(c) for c in cases)
        (root / f"atk_{OP_NAME}{suffix}.json").write_text("[\n" + data + "\n]\n", encoding="utf-8")
