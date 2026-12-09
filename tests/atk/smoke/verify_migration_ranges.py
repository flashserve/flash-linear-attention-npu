"""Check migrated input ranges against zero/scale faults with ATK 26.11.11.

This CPU diagnostic checks discrimination, not NPU acceptance. Run alongside
the mathematical unit checks and the actual smoke runner.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import torch
from atk.case_generator.utils.plugins_register import init_registry
from atk.configs.case_config import CaseConfig
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.executors.dataset_executor import DatasetExecutor
from atk.tasks.post_process.cv_fused_double_benchmark_compare import CvFusedDoubleBenchmarkAccuracyCompare

from cpu_dispatch import load_reference, tensors


def metric_values(comparator, actual, golden):
    results = comparator.get_result(actual, golden)
    return [results[0].max_relative_error, results[1].avg_relative_error,
            results[2].root_mean_squared_error]


def main():
    torch.set_num_threads(1)
    init_registry()
    root = Path(__file__).resolve().parent / "cases"
    for op, case_id in (("chunk_gated_delta_rule_fwd", 199),
                        ("chunk_gated_delta_rule_fwd_prepare", 888),
                        ("solve_tri", 193), ("chunk_kda_fwd_fused", 73)):
        group, = json.loads((root / op / "arch35/cases.json").read_text())
        case, = [item for item in group["cases"] if item["id"] == case_id]
        config = CaseConfig(**case)
        dataset = next(OpsDataset([copy.deepcopy(case)], case["default_seed"]))
        # Follow ATK's own input serialization, dtype conversion and argument naming.
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.pt"
            torch.save(dataset.args, path)
            dataset.args, dataset.kwargs, dataset.backward_args, dataset.backward_kwargs = (
                DatasetExecutor._load_file_and_backward(str(path), config.inputs)
            )
        _, api_type = load_reference(root, dict(group, op=op))
        outputs = []
        for high in (False, True):
            task = SimpleNamespace(case_config=config, backend="cpu", device_id=0,
                                   name="cpu_golden", is_benchmark_task=high,
                                   task_type=["accuracy"], disable_id_seed=False)
            api = api_type(task)
            inputs = copy.deepcopy(dataset)
            api.init_by_input_data(inputs)
            outputs.append(tensors(api(inputs, True)))
        low, golden = outputs
        assert len(low) == len(golden), op
        comparator = CvFusedDoubleBenchmarkAccuracyCompare(config)
        for index, (control, gold) in enumerate(zip(low, golden)):
            assert gold.dtype == torch.float64, (op, index, gold.dtype)
            assert control.shape == gold.shape, (op, index)
            if not gold.count_nonzero().item():
                print(json.dumps(dict(op=op, case_id=case_id, output=index,
                                      skipped="identically zero reference")), flush=True)
                continue
            baseline = metric_values(comparator, control, gold)
            for name, wrong in (("zero", torch.zeros_like(control)),
                                ("wrong_scale", control * 1.5)):
                errors = metric_values(comparator, wrong, gold)
                ratios = [error / base if base else (float("inf") if error else 0)
                          for error, base in zip(errors, baseline)]
                rejected = any(ratio > limit for ratio, limit in zip(ratios, (5, 1.5, 1.5)))
                print(json.dumps(dict(op=op, case_id=case_id, output=index,
                                      fault=name, rejected=rejected,
                                      ratios=[value if value != float("inf") else "inf" for value in ratios])), flush=True)
                assert rejected, (op, case_id, index, name, ratios)


if __name__ == "__main__":
    main()
