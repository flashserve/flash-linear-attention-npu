"""Mandatory CPU installation gate for daily wheels, before either publisher."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
POLICY = 'cpu-install-v1'
FILES = ('daily_install_gate.py', 'install_daily.py', 'constraints-cpu-torch212.txt')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def policy_digest():
    return hashlib.sha256(''.join(digest(ROOT / name) for name in FILES).encode()).hexdigest()


def daily_latest_enabled():
    mode = os.environ.get('FLA_PKG_DAILY_DESTINATIONS', 'history,latest')
    if mode not in ('history', 'history,latest'):
        raise RuntimeError('FLA_PKG_DAILY_DESTINATIONS must be history or history,latest')
    return mode == 'history,latest'


def ensure_cpu_install(wheel: Path, arch: str) -> dict:
    wheel = wheel.resolve(strict=True)
    machine = {'arm': 'aarch64', 'x86': 'x86_64'}.get(arch)
    if machine != platform.machine() or not wheel.name.endswith('_' + machine + '.whl'):
        raise RuntimeError('CPU installation gate must run on the wheel native architecture')
    identity = {'policy': POLICY, 'policy_sha256': policy_digest(),
                'wheel': wheel.name, 'sha256': digest(wheel), 'arch': arch}
    receipt = wheel.with_suffix('.cpu-install.json')
    try:
        previous = json.loads(receipt.read_text())
        if previous.get('status') == 'success' and all(previous.get(k) == v for k, v in identity.items()):
            return previous
    except (OSError, ValueError):
        pass
    from docker_config import ARM_IMAGE, X86_IMAGE
    image = os.environ.get('FLA_PKG_DOCKER_IMAGE' if arch == 'arm' else 'FLA_PKG_X86_DOCKER_IMAGE') or (ARM_IMAGE if arch == 'arm' else X86_IMAGE)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', image], text=True).strip()
    reports = wheel.parent / ('install-check-' + identity['sha256'][:16])
    reports.mkdir(exist_ok=True)
    cache = Path(os.getenv('FLA_PKG_RUN_ROOT', ROOT)) / '.cpu-install-cache'
    cache.mkdir(exist_ok=True)
    command = ['docker', 'run', '--rm', '--network', 'host', '--cpus', '4', '--memory', '12g',
               '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/tmp', '-e', 'PYTHONDONTWRITEBYTECODE=1',
               '-v', f'{wheel}:/wheel/{wheel.name}:ro',
               '-v', f'{reports}:/reports', '-v', f'{cache}:/tmp/.cache/pip']
    for name in FILES:
        command += ['-v', f'{ROOT / name}:/gate/{name}:ro']
    # Whitelist networking only: no publishing credentials enter the test container.
    for key in ('http_proxy', 'https_proxy', 'no_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY'):
        if key in os.environ:
            command += ['-e', key]
    command += ['--entrypoint', 'python3', image_id, '/gate/daily_install_gate.py',
                '--inside', '/wheel/' + wheel.name]
    log = reports / 'install.log'
    print('[cpu-install] START ' + wheel.name, flush=True)
    for attempt in range(2):
        with log.open('a') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode == 0:
            break
        print('[cpu-install] attempt failed; log=' + str(log), flush=True)
    if result.returncode:
        raise RuntimeError('CPU installation gate failed; upload blocked: ' + str(log))
    # The subprocess must produce its runtime verification, not just exit zero.
    runtime = json.loads((reports / 'runtime.json').read_text())
    if runtime != {'torch': '2.12.0+cpu', 'torch_npu': '2.12.0', 'cuda': None, 'unwanted': [], 'pip_check': True}:
        raise RuntimeError('CPU runtime evidence is missing or inconsistent')
    if digest(wheel) != identity['sha256']:
        raise RuntimeError('Wheel changed while installation was being validated')
    record = dict(identity, status='success', image_id=image_id, runtime=runtime,
                  checked_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), report_dir=str(reports))
    temp = receipt.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2) + '\n')
    temp.replace(receipt)
    print('[cpu-install] PASS ' + wheel.name, flush=True)
    return record


def inside(wheel):
    subprocess.run([sys.executable, '-m', 'venv', '/tmp/runtime'], check=True)
    python = '/tmp/runtime/bin/python'
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
    subprocess.run([python, '/gate/install_daily.py', '--wheel', wheel,
                    '--report', '/reports/resolve.json', '--install'], check=True, env=env)
    probe = """import importlib.metadata as m,json,torch
names=[d.metadata.get('Name','').lower().replace('_','-') for d in m.distributions()]
bad=[n for n in names if n.startswith(('nvidia-','cuda-'))]
assert not bad,bad
assert m.version('torch')=='2.12.0+cpu' and m.version('torch-npu')=='2.12.0'
assert torch.version.cuda is None
print(json.dumps({'torch':m.version('torch'),'torch_npu':m.version('torch-npu'),'cuda':None,'unwanted':bad,'pip_check':True}))
"""
    subprocess.run([python, '-m', 'pip', 'check'], check=True, env=env)
    result = subprocess.check_output([python, '-c', probe], env=env, text=True)
    Path('/reports/runtime.json').write_text(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', required=True)
    inside(parser.parse_args().inside)
