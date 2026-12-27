"""Generate the chunk_gated_delta_rule_bwd_finalize boundary cases for smoke CI and ATK."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gdn_smoke_cases import accuracy_cases, main

OP = "chunk_gated_delta_rule_bwd_finalize"


if __name__ == "__main__":
    main(OP)
else:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig

    @GENERATOR_REGISTRY.register("generator_chunk_gated_delta_rule_bwd_finalize")
    class Generator(CaseGenerator):
        def __init__(self, config):
            super().__init__(config)
            self.cases = accuracy_cases(OP)
            self.length = len(self.cases)
            self.index = 0

        def generate(self):
            case = CaseConfig(**self.cases[self.index])
            self.index += 1
            return case
