# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Freeze native-launch accuracy cases; model and memory cases have separate sources."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_matrix import SEEDS, composition_specs


def accuracy_specs():
    for seed in SEEDS:
        for ratio in range(1, 17):
            for gate in ("bf16", "fp32"):
                for beta in ("bf16", "fp32"):
                    yield dict(seed=seed, ratio=ratio, gate_dtype=gate, beta_dtype=beta)
        for layout in ("BSND", "BNSD"):
            for tokens, cu in [(1, None), (63, None), (64, None), (65, None),
                               (129, None), (192, [0, 64, 192]),
                               (129, [0, 1, 66, 129]), (128, [0, 0, 64, 128])]:
                yield dict(seed=seed, tokens=tokens, layout=layout, cu=cu)
        for profile in ("unit_uniform", "unit_normal"):
            yield dict(seed=seed, tokens=129, profile=profile)
        for layout in ("TND", "NTD"):
            yield dict(seed=seed, tokens=129, layout=layout, cu=[0, 1, 66, 129])
    for seed in SEEDS:
        yield from composition_specs(seed)


def payload(index, spec):
    return dict(id=index, default_seed=spec.get("seed", SEEDS[0]), name="chunk_kda_fwd",
                aclnn_name="ChunkKdaFwd", version="v2.1", api="pytorch",
                api_type="executor_chunk_kda_fwd_native", expected_error_msg=None,
                backward=False, standard=dict(acc="equal", perf="not_key"),
                outputs=None, inputs=[
                    dict(name="marker", type="tensor", required=True, dtype="bf16",
                         shape=[1], range_values=[0, 0], backward=False),
                    dict(name="case_spec", type="attr", required=True, dtype="non_param",
                         shape=None, range_values=json.dumps(spec, separators=(",", ":")), backward=False)])


try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig
except ModuleNotFoundError:
    pass
else:
    @GENERATOR_REGISTRY.register("generator_chunk_kda_fwd_native")
    class NativeGenerator(CaseGenerator):
        def __init__(self, config):
            super().__init__(config)
            self.cases = iter(CaseConfig(**payload(i, spec)) for i, spec in enumerate(accuracy_specs()))
            self.length = sum(1 for _ in accuracy_specs())

        def generate(self):
            return next(self.cases)


if __name__ == "__main__":
    path = Path(__file__).with_name("atk_chunk_kda_fwd.json")
    cases = [payload(i, spec) for i, spec in enumerate(accuracy_specs())]
    path.write_text("[\n" + ",\n".join(json.dumps(case, separators=(",", ":")) for case in cases) + "\n]\n")
    print(f"accuracy cases: {len(cases)}")
