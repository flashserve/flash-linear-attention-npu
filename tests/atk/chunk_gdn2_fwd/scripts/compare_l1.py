"""Compare one saved GDN2 output using installed CT L1; exit 1 for precision failure."""

import argparse
from dataclasses import asdict, is_dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path


def json_value(value):
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if hasattr(value, "item"):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def compare_chunked_arrays(test_data, golden_data, bench_data, config, *, chunk_elements=1_000_000):
    """Aggregate CT 0.6.1 L1 metrics from bounded-memory flat slices."""
    import numpy as np
    import torch
    from ct.dual_compare import DualBenchmarkValidator, MetricResult

    if chunk_elements <= 0:
        raise ValueError('chunk_elements must be positive')

    def flat(data):
        if isinstance(data, torch.Tensor):
            if not data.is_floating_point() or not data.is_contiguous():
                raise ValueError('Torch outputs must be contiguous floating-point tensors')
            return data.view(-1)
        array = np.asarray(data)
        if array.dtype.kind != 'f':
            raise ValueError('Outputs must be floating-point arrays')
        return array.reshape(-1)

    arrays = [flat(x) for x in (test_data, golden_data, bench_data)]
    lengths = [x.numel() if isinstance(x, torch.Tensor) else x.size for x in arrays]
    if len(set(lengths)) != 1:
        raise ValueError(f'Output element counts differ: {lengths}')
    total_size = int(lengths[0])
    if total_size == 0:
        raise ValueError('Expected nonempty floating-point outputs')

    validator = DualBenchmarkValidator(config)
    acc = {
        role: {'max_re': 0.0, 'nan_max': False, 'mean_weighted': [],
               'large_count': 0, 'squared_error_sum': [], 'small_err_count': 0,
               'small_total_count': 0, 'total_count': 0}
        for role in ('test', 'bench')
    }
    stats = {
        role: {'count': 0, 'finite_count': 0, 'nan_count': 0, 'inf_count': 0,
               'mean': 0.0, 'm2': 0.0, 'max': -math.inf, 'min': math.inf}
        for role in ('test', 'golden', 'bench')
    }
    inf_nan_success = True
    inf_nan_fail_count = 0
    inf_nan_fail_samples = []
    failed_chunks = []
    chunk_count = 0

    def numpy_slice(source, start, stop):
        part = source[start:stop]
        if isinstance(part, torch.Tensor):
            if part.dtype == torch.bfloat16:
                part = part.float()
            return part.numpy()
        return np.asarray(part)

    def update_stats(current, values):
        values = np.asarray(values, dtype=np.float64)
        current['count'] += int(values.size)
        current['nan_count'] += int(np.isnan(values).sum())
        current['inf_count'] += int(np.isinf(values).sum())
        finite = values[np.isfinite(values)]
        n = int(finite.size)
        current['finite_count'] += n
        if not n:
            return
        local_min, local_max = float(np.min(finite)), float(np.max(finite))
        current['min'] = min(current['min'], local_min)
        current['max'] = max(current['max'], local_max)
        local_mean = float(np.mean(finite))
        local_m2 = float(np.sum((finite - local_mean) ** 2))
        old_n = current['finite_count'] - n
        if old_n == 0:
            current['mean'], current['m2'] = local_mean, local_m2
        else:
            delta = local_mean - current['mean']
            new_n = old_n + n
            current['mean'] += delta * n / new_n
            current['m2'] += local_m2 + delta * delta * old_n * n / new_n

    for start in range(0, total_size, chunk_elements):
        stop = min(start + chunk_elements, total_size)
        parts = [numpy_slice(x, start, stop) for x in arrays]
        result = validator.compare(*parts)
        chunk_count += 1
        for role, values in zip(('test', 'golden', 'bench'), parts):
            update_stats(stats[role], values)
        for role in ('test', 'bench'):
            metric = result[f'metrics_{role}']
            current = acc[role]
            if math.isnan(metric.max_re):
                current['nan_max'] = True
            else:
                current['max_re'] = max(current['max_re'], metric.max_re)
            large_count = metric.total_count - metric.small_total_count
            current['large_count'] += large_count
            if large_count:
                current['mean_weighted'].append(metric.mean_re * large_count)
                current['squared_error_sum'].append(metric.rmse * metric.rmse * large_count)
            current['small_err_count'] += metric.small_err_count
            current['small_total_count'] += metric.small_total_count
            current['total_count'] += metric.total_count
        if not result['checks']['inf_nan']:
            inf_nan_success = False
            details = (result.get('diagnosis') or {}).get('inf_nan_failures') or {}
            inf_nan_fail_count += int(details.get('count', 0))
            for sample in details.get('samples', []):
                if len(inf_nan_fail_samples) < 10:
                    sample = dict(sample)
                    sample['index'] = int(sample['index']) + start
                    inf_nan_fail_samples.append(sample)
        if not result['success']:
            failed_chunks.append({'start': start, 'stop': stop,
                                  'checks': result['checks'],
                                  'diagnosis': result.get('diagnosis')})

    def aggregate_metric(role):
        current = acc[role]
        count = current['large_count']
        mean_re = math.fsum(current['mean_weighted']) / count if count else 0.0
        rmse = math.sqrt(math.fsum(current['squared_error_sum']) / count) if count else 0.0
        max_re = float('nan') if current['nan_max'] else current['max_re']
        return MetricResult(float(max_re), float(mean_re), float(rmse),
                            int(current['small_err_count']),
                            int(current['small_total_count']), int(current['total_count']))

    m_test, m_bench = aggregate_metric('test'), aggregate_metric('bench')

    def ratio_fp(num, den):
        if math.isnan(den) or math.isinf(den):
            return 99999.0
        return num / max(den, config.small_val_thd)

    ratios = {
        'max_re_ratio': ratio_fp(m_test.max_re, m_bench.max_re),
        'mean_re_ratio': ratio_fp(m_test.mean_re, m_bench.mean_re),
        'rmse_ratio': ratio_fp(m_test.rmse, m_bench.rmse),
        'small_err_ratio': m_test.small_err_count / max(m_bench.small_err_count, 1.0),
    }
    small_total = m_test.small_total_count
    small_stats = {
        'total_count': m_test.total_count,
        'small_total_count': small_total,
        'small_total_percent': 100 * small_total / m_test.total_count if m_test.total_count else 0.0,
        'test_small_err_count': m_test.small_err_count,
        'test_small_err_percent': 100 * m_test.small_err_count / small_total if small_total else 0.0,
        'bench_small_err_count': m_bench.small_err_count,
        'bench_small_err_percent': 100 * m_bench.small_err_count / small_total if small_total else 0.0,
    }
    checks = {
        'inf_nan': inf_nan_success,
        'max_re': ratios['max_re_ratio'] <= config.ratio_max_re_thd,
        'mean_re': ratios['mean_re_ratio'] <= config.ratio_mean_re_thd,
        'rmse': ratios['rmse_ratio'] <= config.ratio_rmse_thd,
        'small_err': ratios['small_err_ratio'] <= config.ratio_small_err_count_thd,
    }
    data_stats = {}
    for role, current in stats.items():
        count = current['finite_count']
        data_stats[role] = {
            'count': current['count'], 'finite_count': count,
            'nan_count': current['nan_count'], 'inf_count': current['inf_count'],
            'max': current['max'] if count else float('nan'),
            'min': current['min'] if count else float('nan'),
            'mean': current['mean'] if count else float('nan'),
            'median': None,
            'var': current['m2'] / count if count else float('nan'),
        }
    diagnosis = None
    if not all(checks.values()):
        diagnosis = {'chunk_count': chunk_count, 'failed_chunks': failed_chunks}
        if not inf_nan_success:
            diagnosis['inf_nan_failures'] = {
                'count': inf_nan_fail_count, 'samples': inf_nan_fail_samples}
    return {
        'success': all(checks.values()), 'metrics_test': m_test,
        'metrics_bench': m_bench, 'ratios': ratios,
        'small_value_stats': small_stats, 'data_stats': data_stats,
        'checks': checks, 'diagnosis': diagnosis,
        'chunked_aggregation': {
            'chunk_count': chunk_count, 'chunk_elements': chunk_elements,
            'method': 'CT DualBenchmarkValidator per flat slice; global L1 metrics aggregated without threshold changes',
            'data_stats_median': 'omitted to bound memory; median is diagnostic and does not affect acceptance',
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, help="Saved DUT output")
    parser.add_argument("gt", type=Path, help="Independent high-precision CPU truth")
    parser.add_argument("bench", type=Path, help="Fixed-version FLA reference output")
    parser.add_argument("--dtype", required=True, choices=("bfloat16", "float16", "float32"),
                        help="Logical dtype of the output, even if BF16 was saved as FP32")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--chunk-elements", type=int, default=1_000_000,
                        help="Flat elements per CT slice for outputs larger than 5 million")
    args = parser.parse_args()

    # Comparison is CPU-only; do not import the NPU backend or change the installed environment.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import numpy as np
    import torch
    from ct.dual_compare import DualBenchmarkValidator, resolve_dual_config

    def load(path):
        if path.suffix == ".npy":
            value = np.load(path, allow_pickle=False, mmap_mode='r')
        elif path.suffix in (".pt", ".pth"):
            tensor = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Expected one Tensor in {path}")
            value = tensor.detach()
        else:
            raise ValueError(f"Unsupported output file: {path}")
        if value.numel() == 0 if isinstance(value, torch.Tensor) else value.size == 0:
            raise ValueError(f"Expected a nonempty floating-point output in {path}")
        if isinstance(value, torch.Tensor):
            if not value.is_floating_point() or not value.is_contiguous():
                raise ValueError(f"Expected a contiguous floating-point tensor in {path}")
        elif value.dtype.kind not in "f":
            raise ValueError(f"Expected a nonempty floating-point output in {path}")
        return value

    test, gt, bench = (load(path) for path in (args.test, args.gt, args.bench))
    if test.shape != gt.shape or test.shape != bench.shape:
        raise ValueError(f"Output shapes differ: {test.shape}, {gt.shape}, {bench.shape}")
    config, _ = resolve_dual_config(level="L1", dtype=args.dtype)
    element_count = test.numel() if isinstance(test, torch.Tensor) else test.size
    if element_count > 5_000_000:
        result = compare_chunked_arrays(test, gt, bench, config,
                                        chunk_elements=args.chunk_elements)
    else:
        def as_numpy(value):
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.bfloat16:
                    value = value.float()
                return value.numpy()
            return np.asarray(value)
        result = DualBenchmarkValidator(config).compare(
            as_numpy(test), as_numpy(gt), as_numpy(bench))
    report = json_value({"ct_version": importlib.metadata.version("ct-tool"),
                         "level": "L1", "logical_output_dtype": args.dtype,
                         "shape": test.shape, "config": config,
                         "inputs": {"test": str(args.test.resolve()), "gt": str(args.gt.resolve()),
                                    "bench": str(args.bench.resolve())}, "result": result})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"CT L1 {'PASS' if result['success'] else 'FAIL'}; report={args.report}")
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
