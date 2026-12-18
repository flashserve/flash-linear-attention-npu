"""Generate three reproducible samples for every width and checkpoint mode."""

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


@GENERATOR_REGISTRY.register("generator_chunk_gdn2_bwd")
class Generator(CaseGenerator):
    def after_case_config(self, case_config):
        index = self.index - 1
        profile = (index // 2) % 10
        seed = (43919, 71633, 97327)[index // 20 % 3]
        spec = dict(op="chunk_gdn2_bwd", profile=profile, saved=bool(index % 2), seed=seed,
                    chunk_size=32 if index < 60 else 64)
        case_config.id = index
        case_config.default_seed = seed
        case_config.name = f"chunk_gdn2_bwd_{index:02d}"
        for item in case_config.inputs:
            if item.name in spec:
                item.range_values = spec[item.name]
            if item.name == "low_precision_marker":
                item.dtype = ("fp32", "bf16", "fp16")[profile % 3]
        return case_config
