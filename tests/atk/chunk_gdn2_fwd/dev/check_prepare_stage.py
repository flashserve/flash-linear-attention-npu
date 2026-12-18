"""Run unchanged Stage checkers in one CPU process to reuse Torch imports."""
import argparse
from pathlib import Path
import runpy
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('stage', type=int, choices=(0, 1, 2, 3, 5, 6, 8))
p.add_argument('directory')
a = p.parse_args()
checks = [('check_trace.py', [])]
for stage, script in ((2, 'check_stage2.py'), (3, 'check_stage3.py'),
                      (5, 'check_stage45.py'), (6, 'check_stage6.py'),
                      (8, 'check_stage7.py')):
    if a.stage >= stage:
        checks.append((script, []))
checks.append(('stage0.py', ['compare']))
if a.stage >= 1:
    checks.append(('check_stage1.py', []))
for script, extra in checks:
    path = Path(__file__).parent / script
    sys.argv = [str(path), *extra, a.directory]
    try:
        runpy.run_path(str(path), run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
