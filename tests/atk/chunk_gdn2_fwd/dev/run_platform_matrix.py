"""Replay immutable fixed-FLA inputs through the installed Stable GDN2 entry.

Serial NPU execution; CT0.6.1 L1 uses CPU FP64 gt and saved fixed-FLA bench.
This development matrix does not replace formal ATK or performance acceptance.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
DEV = Path(__file__).resolve().parent
BASE = {
    ('bf16', 64): 'reference_varlen_bf16_d64_20261118',
    ('bf16', 128): 'reference_varlen_bf16_d128_unit_off',
    ('fp16', 64): 'reference_dense_fp16_d64_cached',
    ('fp16', 128): 'reference_varlen_fp16_d128',
}


def cases(matrix):
    result = []
    layouts = ['BSND', 'BNSD', 'TND', 'NTD'] if matrix == 'representative' else ['NTD']
    for (dtype, dim), ref in BASE.items():
        for layout in layouts:
            result.append(dict(name=f'{dtype}_d{dim}_{layout}', reference=ref,
                               layout=layout, noncontiguous=False))
        if matrix == 'representative':
            result.append(dict(name=f'{dtype}_d{dim}_NTD_strided', reference=ref,
                               layout='NTD', noncontiguous=True))
    if matrix == 'representative':
        for mode in ['softplus', 'safe']:
            for dtype in ['bfloat16', 'float16']:
                for dim in [64, 128]:
                    result.append(dict(name=f'raw_{mode}_{dtype}_d{dim}',
                        reference=f'reference_raw_{mode}_{dtype}_d{dim}_20261118',
                        layout='BSND', noncontiguous=False))
        result.append(dict(name='model13_noinitial',
            reference='reference_model13_bfloat16_d128_20261118',
            layout='BSND', noncontiguous=False))
    result.append(dict(name='fp16_d64_noinitial',
        reference='reference_noinitial_float16_d64_20261118',
        layout='BSND', noncontiguous=False))
    result.append(dict(name='bf16_d128_compose', reference=BASE['bf16', 128],
        layout='BSND', noncontiguous=False, inactive_epsilon_route_probe=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, default=ROOT/'tests/atk/chunk_gdn2_fwd/runs')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--matrix', choices=['smoke', 'representative'], default='smoke')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--list-only', action='store_true')
    args = parser.parse_args()
    selected = cases(args.matrix)
    if args.list_only:
        print(json.dumps(selected, indent=2)); return
    if args.output_dir is None:
        parser.error('--output-dir is required; use a new directory')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    refs = args.reference_root.resolve()
    for spec in selected:
        ref = refs/spec['reference']
        for name in ['inputs.pt', 'reference_report.json', 'attn_out_fla.pt', 'final_state_fla.pt']:
            if not (ref/name).is_file():
                raise FileNotFoundError(f'{ref/name}: unpack the archived reference bundle first')
    if importlib.metadata.version('ct-tool') != '0.6.1':
        raise RuntimeError('This matrix requires the frozen CT0.6.1 L1 defaults')
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    import torch
    import torch_npu
    import fla_npu
    env = dict(python=sys.executable, torch=torch.__version__,
               torch_npu=torch_npu.__version__, ct='0.6.1',
               fla_npu=str(Path(fla_npu.__file__).resolve()),
               device=args.device, device_name=torch.npu.get_device_name(args.device),
               cann_root=str(Path(os.environ.get('ASCEND_HOME_PATH', '/usr/local/Ascend/cann')).resolve()))
    report = dict(scope='development correctness; not ATK/performance acceptance',
        acceptance='CT0.6.1 L1; CPU FP64 gt / pinned FLA saved bench / installed AscendC DUT',
        environment=env, cases=[], success=False)
    for i, spec in enumerate(selected, 1):
        d = out/spec['name']; ref = refs/spec['reference']
        print(f'[{i}/{len(selected)}] {spec["name"]}', flush=True)
        def run(script, argv, log, timeout=None):
            with (out/log).open('w') as stream:
                subprocess.run([sys.executable, str(DEV/script), *map(str, argv)],
                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                    check=True, timeout=timeout)
        run('materialize_forward_case.py', [ref, d, '--layout', spec['layout']], spec['name']+'_materialize.log')
        if spec.get('inactive_epsilon_route_probe'):
            x = torch.load(d/'inputs.pt', weights_only=True)
            assert not x.get('use_qk_l2norm_in_kernel', False)
            x['epsilon'] = 2e-6
            torch.save(x, d/'inputs.pt')
            manifest = json.loads((d/'input_manifest.json').read_text())
            manifest.update(input_sha256=hashlib.sha256((d/'inputs.pt').read_bytes()).hexdigest(),
                route_probe='epsilon=2e-6 with norm disabled; inactive mathematically, forces BF16/D128 compose')
            (d/'input_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        argv = [d, '--device', args.device]
        if spec['noncontiguous']: argv += ['--noncontiguous']
        item = dict(spec, reference_inputs_sha256=hashlib.sha256((ref/'inputs.pt').read_bytes()).hexdigest())
        try:
            # The child prints KERNEL_BEGIN after input setup. Bound the entire
            # small-case process too, so a hung kernel cannot leave a long wait.
            run('run_stable_forward.py', argv, spec['name']+'_npu.log', timeout=65)
            run('check_forward_fla.py', [d, ref, '--dut-format', 'pt'], spec['name']+'_ct.log')
            checked = json.loads((d/'forward_fla_report.json').read_text())
            item.update(success=checked['success'], outputs=len(checked['checks']),
                checks={name: {key: v[key] for key in ['ct_l1_success', 'max_abs_error', 'mixed_pass']}
                        for name, v in checked['checks'].items()})
        except (subprocess.SubprocessError, OSError) as exc:
            item.update(success=False, error=str(exc))
            report['cases'].append(item)
            (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
            raise
        report['cases'].append(item)
        (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    report.update(success=all(c['success'] for c in report['cases']),
                  case_count=len(report['cases']), output_checks=sum(c['outputs'] for c in report['cases']))
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ['success', 'case_count', 'output_checks']}, indent=2))


if __name__ == '__main__':
    main()
