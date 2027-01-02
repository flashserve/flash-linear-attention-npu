"""Run normal Prepare from a saved stop=8 case and compare all twelve outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('traced', type=Path)
p.add_argument('normal', type=Path)
p.add_argument('--probe', type=Path, required=True)
p.add_argument('--device', type=int, default=0)
a = p.parse_args()
if a.normal.exists() and any(a.normal.iterdir()):
    raise ValueError('Use an empty output directory')
meta = (a.traced / 'meta.txt').read_text().split()
assert meta[8] == '8', 'Source must be a fully traced Prepare run'
assert json.loads((a.traced / 'stage7_report.json').read_text())['success']
a.normal.mkdir(parents=True, exist_ok=True)
for f in a.traced.iterdir():
    if f.name in ('inputs.pt', 'input_manifest.json', 'storage_dtype.txt', 'head_dim.txt') or (
        f.suffix == '.bin' and not f.stem.endswith('_dut')
    ):
        shutil.copyfile(f, a.normal / f.name)
meta[8] = '7'
(a.normal / 'meta.txt').write_text(' '.join(meta) + '\n')
with (a.normal / 'npu.log').open('w') as log:
    subprocess.run([
        'timeout', '--signal=TERM', '--kill-after=5s', '65s', str(a.probe),
        os.environ['FLA_NPU_OP_API_LIB'], str(a.normal), str(a.device),
    ], stdout=log, stderr=subprocess.STDOUT, check=True)
names = ('gk', 'aqk', 'akk', 'w', 'u', 'qg', 'kg', 'qg_scaled',
         'q_hat', 'k_hat', 'q_rstd', 'k_rstd')
checks = {}
for name in names:
    traced = (a.traced / f'{name}_dut.bin').read_bytes()
    normal = (a.normal / f'{name}_dut.bin').read_bytes()
    checks[name] = bool(traced) and normal == traced
report = dict(success=all(checks.values()), source=str(a.traced),
              input_sha256=hashlib.sha256((a.normal / 'inputs.pt').read_bytes()).hexdigest(),
              checks=checks, scope='normal/trace consistency; not independent precision acceptance')
(a.normal / 'normal_vs_trace_report.json').write_text(json.dumps(report, indent=2) + '\n')
print(report)
raise SystemExit(0 if report['success'] else 1)
