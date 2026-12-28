# SPDX-License-Identifier: BSD-3-Clause
"""Generate only ATK accuracy candidates. Performance and MSS have independent selections."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from flashgdn_cases import CASES, tensor_specs


SEEDS = (1462, 1463, 1464)


@GENERATOR_REGISTRY.register("generator_flashgdn_fwd")
class FlashGdnFwdGenerator(CaseGenerator):
    def after_case_config(self, case_config):
        index = max(0, int(self.index) - 1)
        position, seed_index = divmod(index, len(SEEDS))
        name = list(CASES)[position % len(CASES)]
        case = CASES[name]
        case_config.id = index
        case_config.default_seed = SEEDS[seed_index]
        case_config.name = f"flashgdn_fwd_{index:03d}_{name}"
        inputs = {item.name: item for item in case_config.inputs}
        selected = []
        for key, shape, dtype, bounds in tensor_specs(case):
            item = inputs[key]
            item.shape = list(shape)
            item.dtype = dtype
            item.range_values = list(bounds)
            selected.append(item)
        inputs["case_spec"].range_values = json.dumps(asdict(case), separators=(",", ":"))
        case_config.inputs = [*selected, inputs["case_spec"]]
        return case_config
