#!/usr/bin/env python3
"""Resolve a daily installation with CPU torch pins; --install applies it in a venv."""
import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import urllib.parse

SKILL = Path(__file__).resolve().parent
PINS = {'torch': '2.12.0+cpu', 'torch-npu': '2.12.0'}
CPU_INDEX = 'https://download.pytorch.org/whl/cpu'


def normalized(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def gpu_packages(names):
    return sorted(name for name in names if normalized(name).startswith(('nvidia-', 'cuda-')))


def validate_report(report, installed):
    selected = {normalized(item['metadata']['name']): item for item in report['install']}
    forbidden = gpu_packages(selected)
    if 'triton' in selected:
        forbidden.append('triton')  # A CPU torch install must not introduce upstream NVIDIA Triton.
    if forbidden:
        raise RuntimeError('Unexpected GPU dependencies in install plan: ' + ', '.join(forbidden))
    for name, version in PINS.items():
        actual = selected[name]['metadata']['version'] if name in selected else installed.get(name)
        if actual != version:
            raise RuntimeError('CPU profile version mismatch: ' + name + '=' + str(actual))
    if 'torch' in selected:
        url = urllib.parse.urlsplit(selected['torch']['download_info']['url'])
        if url.hostname not in ('download.pytorch.org', 'download-r2.pytorch.org') or '/whl/cpu/' not in url.path:
            raise RuntimeError('torch must resolve from the official CPU wheel index')
    return {name: item['metadata']['version'] for name, item in selected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--wheel', help='Existing local wheel; no re-download')
    source.add_argument('--tier', choices=('a2', 'a3', 'a5'))
    parser.add_argument('--version', help='Exact daily version; required with --tier')
    parser.add_argument('--report', required=True, help='Output path for the pip resolution report')
    parser.add_argument('--install', action='store_true', help='Install after validating the resolution; default is dry-run')
    parser.add_argument('--index-url', default='https://pypi.org/simple')
    args = parser.parse_args()
    if sys.platform != 'linux' or platform.machine() not in ('aarch64', 'x86_64') or sys.version_info[:2] != (3, 12):
        raise RuntimeError('This verified installation profile requires native Linux ARM/x86 and Python 3.12')
    if args.install and sys.prefix == sys.base_prefix:
        raise RuntimeError('Activate a dedicated Python 3.12 venv before --install')
    if args.wheel:
        wheel = Path(args.wheel).resolve(strict=True)
        match = re.fullmatch(r'flash_linear_attention_npu_(a[235])-.+\.whl', wheel.name)
        if not match or args.version:
            raise RuntimeError('Use one tiered FLA wheel; --version applies only with --tier')
        tier = match[1]
        requirement = str(wheel)
    else:
        if not args.version or not re.fullmatch(r'[0-9][0-9A-Za-z.+_-]*', args.version):
            raise RuntimeError('Specify an exact daily --version')
        tier = args.tier
        requirement = 'flash-linear-attention-npu-' + tier + '==' + args.version
    installed = {normalized(d.metadata['Name']): d.version for d in metadata.distributions() if d.metadata.get('Name')}
    if args.install:
        unwanted = gpu_packages(installed)
        other_tiers = [name for name in installed if name.startswith('flash-linear-attention-npu-')
                       and name != 'flash-linear-attention-npu-' + tier]
        if unwanted or other_tiers:
            raise RuntimeError('Use a clean venv; existing GPU/other-tier packages: ' + ', '.join(unwanted + other_tiers))
    report = Path(args.report).resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PIP_', 'OBS_', 'GITHUB_', 'FLA_'))
           and k not in ('PYTHONPATH', 'PYTHONHOME')}
    env.update(PIP_CONFIG_FILE='/dev/null', PIP_DISABLE_PIP_VERSION_CHECK='1', TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    command = [sys.executable, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:',
               '--timeout', '30', '--retries', '2', '--index-url', args.index_url,
               '--extra-index-url', CPU_INDEX,
               '--constraint', str(SKILL / 'constraints-cpu-torch212.txt'),
               'torch==' + PINS['torch'], 'torch-npu==' + PINS['torch-npu'], requirement]
    if not args.wheel:
        command += ['--find-links', 'https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/flash-linear-attention-npu-' + tier + '/latest/']
    plan_command = command + ['--dry-run', '--report', str(report)]
    if not args.install:
        plan_command.append('--ignore-installed')
    subprocess.run(plan_command, check=True, env=env)
    selected = validate_report(json.loads(report.read_text()), installed if args.install else {})
    print('CPU_DEPENDENCIES_VERIFIED: ' + json.dumps(selected, sort_keys=True), flush=True)
    if args.install:
        subprocess.run(command + ['--report', str(report.with_name(report.stem + '-installed.json'))], check=True, env=env)
        subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True, env=env)
        probe = '''import importlib.metadata as m,json,torch
names=[d.metadata.get('Name','').lower().replace('_','-') for d in m.distributions()]
bad=[n for n in names if n.startswith(('nvidia-','cuda-'))]
assert not bad,bad
assert m.version('torch')=='2.12.0+cpu' and m.version('torch-npu')=='2.12.0'
assert torch.version.cuda is None,torch.version.cuda
print(json.dumps({'torch':torch.__version__,'torch_npu':m.version('torch-npu'),'cuda':torch.version.cuda,'unwanted':bad}))
'''
        subprocess.run([sys.executable, '-c', probe], check=True, env=env)
        print('INSTALLED: CPU profile and pip check passed; NPU execution has not been tested.')
    else:
        print('DRY_RUN_ONLY: no packages installed. Add --install inside a dedicated venv to apply.')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print('INSTALLATION FAILED: ' + str(exc), file=sys.stderr)
        sys.exit(1)
