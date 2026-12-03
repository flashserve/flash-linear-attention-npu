#!/usr/bin/env python3
"""Executed inside a device-free container; JSON expected versions in argv[1]."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys


def inspect(expected):
    facts = {'architecture': platform.machine(), 'python': platform.python_version(),
             'glibc': platform.libc_ver()[1]}
    for name in ('torch', 'torch-npu'):
        facts[name] = metadata.version(name)
    for name in ('gcc', 'g++', 'gcc-11', 'g++-11'):
        facts[name] = subprocess.check_output([name, '-dumpfullversion'], text=True).strip()
    infos = list(Path('/usr/local/Ascend').glob('ascend-toolkit/*/*/ascend_toolkit_install.info'))
    infos += list(Path('/usr/local/Ascend').glob('ascend-toolkit/*/ascend_toolkit_install.info'))
    versions = set()
    for path in infos:
        for line in path.read_text(errors='replace').splitlines():
            match = re.fullmatch(r'(?:version|version_dir)\s*=\s*[\"\']?([0-9]+\.[0-9]+\.[0-9]+)[\"\']?', line.strip())
            if match:
                versions.add(match[1])
    facts['cann'] = sorted(versions)
    lib = subprocess.check_output(['g++-11', '-print-file-name=libstdc++.so.6'], text=True).strip()
    facts['GLIBCXX_3.4.29'] = b'GLIBCXX_3.4.29\x00' in Path(lib).read_bytes()
    errors = []
    for key in ('architecture', 'torch', 'torch-npu'):
        if facts[key].split('+')[0] != expected[key]:
            errors.append(key)
    if tuple(sys.version_info[:2]) != (3, 12):
        errors.append('python')
    if versions != {expected['cann']}:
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


if __name__ == '__main__':
    result = inspect(json.loads(sys.argv[1]))
    print(json.dumps(result, sort_keys=True))
    sys.exit(0 if result['passed'] else 1)
