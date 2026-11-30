from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


def layout(scenario):
    # Ordinary varlen, ordinary BF16 cache, deferred Q=6/8, six-token model replay.
    t, h, n, b, q, deferred, bf_state, time_major = [
        (9, 128, 2, 2, 6, False, False, False),
        (5, 160, 1, 2, 4, False, True, True),
        (12, 128, 2, 2, 6, True, False, True),
        (16, 192, 3, 2, 8, True, False, False),
        (6, 4096, 64, 1, 6, False, False, False),
        (6, 4096, 64, 1, 6, True, False, False),
        (7, 128, 1, 2, 4, False, True, False),
    ][scenario]
    p = n * 128
    conv_shape = [3, q + 2, 3 * p] if time_major else [3, 3 * p, q + 2]
    shapes = [[t, h], [3*p+n+256, h], [p, 128], [p, 128], [3*p, 1, 4], [n], [p], [128],
              [h, p], conv_shape, [3, n, 128, 128], [b, n, q, 128], [b, n, q, 256]]
    types = ["bf16", "bf16", "bf16", "bf16", "fp32", "fp32", "fp32",
             "bf16" if scenario in (1, 3) else "fp32", "bf16", "bf16",
             "bf16" if bf_state else "fp32", "fp32", "bf16"]
    return shapes, types, deferred, time_major


@GENERATOR_REGISTRY.register("generator_glm_kda_recover_ssm")
class Generator(CaseGenerator):
    def after_case_config(self, case):
        index = max(0, int(self.index) - 1)
        scenario = (0, 1, 2, 3, 6)[index % 5]
        shapes, types, _, _ = layout(scenario)
        for item, shape, dtype in zip(case.inputs, shapes, types):
            item.shape, item.dtype = shape, dtype
        case.inputs[-1].range_values = scenario
        case.id = index
        case.name = f"glm_kda_recover_ssm_{scenario}_{index}"
        case.default_seed = (437, 911, 2053)[(index // 5) % 3]
        return case
