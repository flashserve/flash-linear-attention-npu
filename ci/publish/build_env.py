"""Native image selection and isolated CPU installation checks. No NPU required."""
from __future__ import annotations

import argparse
import email
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.parse
import zipfile
from pathlib import Path

ARM_IMAGE = 'fla-npu-ci:9.1.0-910b'
X86_IMAGE = 'fla-npu-ci:9.1.0-950'


def select_image():
    parser = argparse.ArgumentParser()
    native = {'aarch64': 'arm', 'x86_64': 'x86'}.get(platform.machine())
    parser.add_argument('arch', nargs='?', choices=('arm', 'x86'), default=native)
    parser.add_argument('--check', action='store_true', help='Verify the native builder image')
    parser.add_argument('--runner', action='store_true', help='Prefer the CI image resolved by the runner account')
    args = parser.parse_args()
    if not args.arch or (args.check and args.arch != native):
        parser.error('A native ARM or x86 builder is required')
    variable = 'FLA_PKG_DOCKER_IMAGE' if args.arch == 'arm' else 'FLA_PKG_X86_DOCKER_IMAGE'
    default = ARM_IMAGE if args.arch == 'arm' else X86_IMAGE
    image = os.getenv(variable, '').strip() or default
    if args.runner and not os.getenv(variable, '').strip():
        # The runner's Docker CLI can resolve the CI tag to an account-specific
        # image and reject the underlying base ID even when both tags exist.
        if subprocess.run(['docker', 'image', 'inspect', image],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            image = 'fla-npu-daily:9.2.1'
    if args.check:
        expected = {'arm': 'linux/arm64', 'x86': 'linux/amd64'}[native]
        actual = subprocess.check_output(['docker', 'image', 'inspect', '--format',
                                          '{{.Os}}/{{.Architecture}}', image], text=True).strip()
        if actual != expected:
            raise SystemExit(f'Builder platform mismatch: {actual} != {expected}')
    print(image)


def supported_torch(architecture, torch, npu):
    pair = (torch.split("+")[0], npu.split("+")[0])
    return pair == ("2.12.0", "2.12.0") or (
        architecture == "aarch64" and pair == ("2.7.1", "2.7.1.post5"))


def installed_cann(root=Path('/usr/local/Ascend')):
    infos = {path.resolve() for folder in ('ascend-toolkit', 'cann')
             for pattern in ('*', '*/*')
             for path in (root / folder).glob(pattern + '/ascend_toolkit_install.info')}
    versions = set()
    for path in infos:
        for line in path.read_text(errors='replace').splitlines():
            match = re.fullmatch(r'(?:version|version_dir)\s*=\s*["\']?([^"\'\s]+)["\']?', line.strip())
            if match:
                versions.add(match[1])
    return sorted(versions)


def matches_cann(versions, expected):
    # OBS names the base version, while the toolkit may report e.g. 9.3.0.P036.
    return len(versions) == 1 and re.fullmatch(re.escape(expected) + r'(?:\.P[0-9]+)?', versions[0]) is not None


def inspect(architecture, expected_cann):
    facts = {'architecture': platform.machine(), 'python': platform.python_version(),
             'glibc': platform.libc_ver()[1], 'cann': installed_cann(), 'expected_cann': expected_cann}
    for name in ('torch', 'torch-npu'):
        facts[name] = metadata.version(name)
    for name in ('gcc', 'g++', 'gcc-11', 'g++-11'):
        facts[name] = subprocess.check_output([name, '-dumpfullversion'], text=True).strip()
    lib = subprocess.check_output(['g++-11', '-print-file-name=libstdc++.so.6'], text=True).strip()
    facts['GLIBCXX_3.4.29'] = b'GLIBCXX_3.4.29\x00' in Path(lib).read_bytes()
    errors = []
    if facts['architecture'] != architecture:
        errors.append('architecture')
    if not supported_torch(architecture, facts['torch'], facts['torch-npu']):
        errors.append('torch/torch-npu')
    if tuple(sys.version_info[:2]) != (3, 12):
        errors.append('python')
    if not matches_cann(facts['cann'], expected_cann):
        errors.append('cann')
    if tuple(int(x) for x in facts['glibc'].split('.')[:2]) < (2, 34):
        errors.append('glibc')
    if not facts['GLIBCXX_3.4.29']:
        errors.append('GLIBCXX_3.4.29')
    if any(facts[name].split('.')[0] != '11' for name in ('gcc', 'g++', 'gcc-11', 'g++-11')):
        errors.append('gcc/g++')
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
    import torch
    facts['torch_import'] = torch.__version__
    facts['torch_cuda'] = torch.version.cuda
    facts['unexpected_gpu_packages'] = sorted(
        d.metadata['Name'] for d in metadata.distributions()
        if d.metadata.get('Name', '').lower().replace('_', '-').startswith(('nvidia-', 'cuda-')))
    if torch.version.cuda is not None or facts['unexpected_gpu_packages']:
        errors.append('CPU-only torch / unwanted NVIDIA-CUDA packages')
    facts['passed'] = not errors
    facts['mismatches'] = errors
    return facts


ROOT = Path(__file__).resolve().parent
POLICY = 'cpu-install-v1'
PINS = {'torch': '2.12.0+cpu', 'torch-npu': '2.12.0'}
EXPECTED_RUNTIME = {'torch': PINS['torch'], 'torch_npu': PINS['torch-npu'],
                    'cuda': None, 'unwanted': [], 'pip_check': True}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def policy_digest():
    return digest(Path(__file__).resolve())


def ensure_cpu_install(wheel: Path, arch: str, channel: str, cann_version: str) -> dict:
    wheel = wheel.resolve(strict=True)
    machine = {'arm': 'aarch64', 'x86': 'x86_64'}.get(arch)
    if machine != platform.machine() or not wheel.name.endswith('_' + machine + '.whl'):
        raise RuntimeError('CPU installation gate must run on the wheel native architecture')
    image = os.environ['FLA_PKG_DOCKER_IMAGE' if arch == 'arm' else 'FLA_PKG_X86_DOCKER_IMAGE']
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', image], text=True).strip()
    identity = {'policy': POLICY, 'policy_sha256': policy_digest(),
                'wheel': wheel.name, 'sha256': digest(wheel), 'arch': arch,
                'channel': channel, 'image_id': image_id, 'cann_version': cann_version}
    receipt = wheel.with_suffix('.cpu-install.json')
    try:
        previous = json.loads(receipt.read_text())
        if previous.get('status') == 'success' and all(previous.get(k) == v for k, v in identity.items()):
            return previous
    except (OSError, ValueError):
        pass
    reports = wheel.parent / ('install-check-' + identity['sha256'][:16])
    reports.mkdir(exist_ok=True)
    cache = Path(os.getenv('FLA_PKG_RUN_ROOT', ROOT)) / '.cpu-install-cache'
    cache.mkdir(exist_ok=True)
    command = ['docker', 'run', '--rm', '--network', 'host', '--cpus', '4', '--memory', '12g',
               '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/tmp', '-e', 'PYTHONDONTWRITEBYTECODE=1',
               '-v', f'{wheel}:/wheel/{wheel.name}:ro',
               '-v', f'{reports}:/reports', '-v', f'{cache}:/tmp/.cache/pip']
    command += ['-v', f'{Path(__file__).resolve()}:/gate/build_env.py:ro']
    cpu_cache = cache.parent / 'cache/cpu'
    if cpu_cache.is_dir():
        command += ['-v', f'{cpu_cache}:/gate/cpu:ro']
    if channel == 'daily':
        dependencies = cache.parent / 'cache/cpu-deps'
        dependencies.mkdir(parents=True, exist_ok=True)
        command += ['-v', f'{dependencies}:/gate/cpu-deps']
    # Whitelist networking only: no publishing credentials enter the test container.
    for key in ('http_proxy', 'https_proxy', 'no_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY'):
        if key in os.environ:
            command += ['-e', key]
    # Use the snapshot image's entrypoint to load the pinned CANN environment.
    command += [image_id, 'python3', '/gate/build_env.py', '--inside', '/wheel/' + wheel.name]
    log = reports / 'install.log'
    print('[cpu-install] START ' + wheel.name, flush=True)
    for attempt in range(2):
        (reports / 'runtime.json').unlink(missing_ok=True)
        with log.open('a') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode == 0:
            break
        print('[cpu-install] attempt failed; log=' + str(log), flush=True)
    if result.returncode:
        raise RuntimeError('CPU installation gate failed; upload blocked: ' + str(log))
    # The subprocess must produce its runtime verification, not just exit zero.
    runtime = json.loads((reports / 'runtime.json').read_text())
    if runtime != EXPECTED_RUNTIME:
        raise RuntimeError('CPU runtime evidence is missing or inconsistent')
    if digest(wheel) != identity['sha256']:
        raise RuntimeError('Wheel changed while installation was being validated')
    record = dict(identity, status='success', runtime=runtime,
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
    subprocess.run([python, '/gate/build_env.py', 'install', wheel], check=True, env=env)
    # The install command writes evidence only after the import and pip checks.
    Path('/reports/resolve-runtime.json').replace('/reports/runtime.json')


# Run in the installation venv so freshly installed packages are visible.
RUNTIME_PROBE = """import importlib.metadata as m,json,torch
names=[d.metadata.get('Name','').lower().replace('_','-') for d in m.distributions()]
bad=[n for n in names if n.startswith(('nvidia-','cuda-'))]
print(json.dumps({'torch':torch.__version__,'torch_npu':m.version('torch-npu'),
                  'cuda':torch.version.cuda,'unwanted':bad,'pip_check':True}))
"""


# Official CPython 3.12 wheel hashes from https://download.pytorch.org/whl/cpu/torch/
CPU_SHA256 = {
    'aarch64': 'ce2ddb880b0813fcc91a737f08fdd973a8115a74c64ccb34e9c09a7964b4d448',
    'x86_64': '5e3dc83725581fa38b7b2e45c58692e30b2a3cde19191af54b675ffcac3840a6',
}
CPU_MIRROR = 'https://mirrors.aliyun.com/pytorch-wheels/cpu/'
PYPI_INDEX = 'https://repo.huaweicloud.com/repository/pypi/simple'
DAILY_DEPS = Path('/gate/cpu-deps')


def cpu_wheel_name(arch):
    return f"torch-{PINS['torch']}-cp312-cp312-manylinux_2_28_{arch}.whl"


def cpu_requirement(arch, cache=None):
    name = cpu_wheel_name(arch)
    url = CPU_MIRROR + urllib.parse.quote(name)
    if cache is not None and (cache / name).is_file():
        url = (cache / name).resolve().as_uri()
    # pip verifies this digest on both the dry run and the installation.
    return f'torch @ {url}#sha256={CPU_SHA256[arch]}'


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
        info = selected['torch']['download_info']
        url = urllib.parse.urlsplit(info['url'])
        arch = platform.machine()
        source = urllib.parse.unquote(url._replace(fragment='').geturl())
        if url.scheme != 'file' and source != CPU_MIRROR + cpu_wheel_name(arch):
            raise RuntimeError('Unexpected CPU torch mirror or wheel')
        digest = info.get('archive_info', {}).get('hashes', {}).get('sha256')
        if not digest or digest != CPU_SHA256.get(arch):
            raise RuntimeError('torch must match the official CPU wheel SHA256')
    return {name: item['metadata']['version'] for name, item in selected.items()}


def dependency_cache(wheel):
    # Share dependencies across Daily tiers and commits with the same requirements.
    with zipfile.ZipFile(wheel) as archive:
        metadata_path, = (p for p in archive.namelist() if p.endswith('.dist-info/METADATA') and p.count('/') == 1)
        requirements = email.message_from_bytes(archive.read(metadata_path)).get_all('Requires-Dist', [])
    arch = platform.machine()
    profile = [arch, sysconfig.get_config_var('SOABI'), PYPI_INDEX, CPU_MIRROR, CPU_SHA256[arch],
               PINS, sorted(requirements)]
    return DAILY_DEPS / hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()


def verified_dependency(path, expected):
    try:
        return not path.is_symlink() and path.is_file() and digest(path) == expected
    except OSError as error:
        print(f'[cpu-install] cannot read cached {path.name}: {error}', flush=True)
        return False


def restore_dependencies(cache, stage):
    # Expose only verified files to pip. A partial hit also seeds pip download.
    try:
        hashes = json.loads((cache / 'sha256.json').read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(hashes, dict) or not hashes:
        return False
    for path in cache.glob('*.whl'):
        if path.name not in hashes or not verified_dependency(path, hashes[path.name]):
            continue
        try:
            os.link(path, stage / path.name)
        except OSError as error:
            print(f'[cpu-install] cannot link cached {path.name}: {error}', flush=True)
            continue
        del hashes[path.name]
    return not hashes


def save_dependencies(cache, stage):
    cache.mkdir(exist_ok=True)
    hashes = {}
    for path in stage.glob('*.whl'):
        hashes[path.name] = digest(path)
        path.replace(cache / path.name)
    manifest = stage / 'sha256.json'
    manifest.write_text(json.dumps(hashes, sort_keys=True))
    manifest.replace(cache / manifest.name)


def cpu_requirements(wheel, cpu):
    return [cpu_requirement(platform.machine(), cpu), 'torch-npu==' + PINS['torch-npu'], str(wheel)]


def download_dependencies(download, stage, wheel, cpu, env):
    subprocess.run(download + ['--dest', str(stage)] + cpu_requirements(wheel, cpu),
                   check=True, env=env)
    (stage / wheel.name).unlink()  # Always install the original, read-only FLA wheel.
    if cpu != stage:
        (stage / cpu_wheel_name(platform.machine())).unlink()


def prepare_dependencies(cache, stage, wheel, download, cpu, env):
    arch = platform.machine()
    torch = cpu_wheel_name(arch)
    hit = restore_dependencies(cache, stage)
    if (stage / torch).is_file():
        cpu = stage
    elif not verified_dependency(cpu / torch, CPU_SHA256[arch]):
        hit = False
        cpu = stage
    print('[cpu-install] dependency cache ' + ('hit' if hit else 'miss'), flush=True)
    if not hit:
        download_dependencies(download, stage, wheel, cpu, env)
    return cpu, hit


def install(wheel, report):
    if sys.platform != 'linux' or platform.machine() not in ('aarch64', 'x86_64') or sys.version_info[:2] != (3, 12):
        raise RuntimeError('This verified installation profile requires native Linux ARM/x86 and Python 3.12')
    if sys.prefix == sys.base_prefix:
        raise RuntimeError('Activate a dedicated Python 3.12 venv for the CPU check')
    wheel = Path(wheel).resolve(strict=True)
    match = re.fullmatch(r'flash_linear_attention_npu_(a[235])-.+\.whl', wheel.name)
    if not match:
        raise RuntimeError('Use one tiered FLA wheel')
    tier = match[1]
    installed = {normalized(d.metadata['Name']): d.version for d in metadata.distributions() if d.metadata.get('Name')}
    unwanted = gpu_packages(installed)
    other_tiers = [name for name in installed if name.startswith('flash-linear-attention-npu-')
                   and name != 'flash-linear-attention-npu-' + tier]
    if unwanted or other_tiers:
        raise RuntimeError('Use a clean venv; existing GPU/other-tier packages: ' + ', '.join(unwanted + other_tiers))
    report.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PIP_', 'OBS_', 'GITHUB_', 'FLA_'))
           and k not in ('PYTHONPATH', 'PYTHONHOME')}
    env.update(PIP_CONFIG_FILE='/dev/null', PIP_DISABLE_PIP_VERSION_CHECK='1', TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    cache = dependency_cache(wheel) if DAILY_DEPS.is_dir() else None
    with tempfile.TemporaryDirectory(dir=DAILY_DEPS if cache else None) as folder:
        stage = Path(folder)
        pins = stage / 'constraints.txt'
        pins.write_text(''.join(f'{name}=={version}\n' for name, version in PINS.items()), encoding='utf-8')
        pip = [sys.executable, '-m', 'pip', '--isolated']
        options = ['--only-binary=:all:', '--timeout', '90', '--retries', '2', '--constraint', str(pins)]
        source = ['--index-url', PYPI_INDEX]
        cpu = Path('/gate/cpu')
        if cache:
            download = pip + ['download'] + options + source
            cpu, hit = prepare_dependencies(cache, stage, wheel, download, cpu, env)
            source = ['--no-index', '--find-links', folder]
        command = pip + ['install'] + options + source + cpu_requirements(wheel, cpu)
        plan_command = command + ['--dry-run', '--report', str(report)]
        try:
            subprocess.run(plan_command, check=True, env=env)
        except subprocess.CalledProcessError:
            # A valid checksum manifest can still omit a required wheel.
            if not cache or not hit:
                raise
            print('[cpu-install] offline resolution failed, refreshing dependencies once', flush=True)
            download_dependencies(download, stage, wheel, cpu, env)
            hit = False
            subprocess.run(plan_command, check=True, env=env)
        selected = validate_report(json.loads(report.read_text()), installed)
        print('CPU_DEPENDENCIES_VERIFIED: ' + json.dumps(selected, sort_keys=True), flush=True)
        subprocess.run(command + ['--report', str(report.with_name(report.stem + '-installed.json'))],
                       check=True, env=env)
        subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True, env=env)
        runtime = json.loads(subprocess.check_output([sys.executable, '-c', RUNTIME_PROBE], env=env, text=True))
        if runtime != EXPECTED_RUNTIME:
            raise RuntimeError(f'CPU runtime mismatch: {runtime}')
        if cache and not hit:
            save_dependencies(cache, stage)
    report.with_name(report.stem + '-runtime.json').write_text(json.dumps(runtime))


def main():
    if sys.argv[1:2] == ["inspect"]:
        facts = inspect(sys.argv[2], sys.argv[3])
        print(json.dumps(facts, sort_keys=True))
        return 0 if facts["passed"] else 1
    if sys.argv[1:2] == ["--inside"]:
        inside(sys.argv[2])
    elif sys.argv[1:2] == ["install"]:
        install(sys.argv[2], Path('/reports/resolve.json'))
    else:
        select_image()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
