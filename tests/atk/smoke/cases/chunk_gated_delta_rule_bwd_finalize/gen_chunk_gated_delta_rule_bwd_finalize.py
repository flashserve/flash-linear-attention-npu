"""Register the frozen chunk_gated_delta_rule_bwd_finalize accuracy cases with ATK."""

import json
from pathlib import Path

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.configs.case_config import CaseConfig


@GENERATOR_REGISTRY.register("generator_chunk_gated_delta_rule_bwd_finalize")
class Generator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)
        case_file = Path(__file__).with_name("atk_chunk_gated_delta_rule_bwd_finalize.json")
        self.cases = json.loads(case_file.read_text(encoding="utf-8"))
        self.length = len(self.cases)
        self.index = 0

    def generate(self):
        case = CaseConfig(**self.cases[self.index])
        self.index += 1
        return case
