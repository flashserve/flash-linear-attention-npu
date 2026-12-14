"""Regression guard for the alternate all-fused GDN2 public API."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OP = ROOT / 'fla/ops/ascendc/gdn2'


def check_source() -> None:
    source = (OP / 'chunk_gdn2_fwd_prepare/op_host/op_api/aclnn_chunk_gdn2_fwd.cpp').read_text()
    assert source.count('return ChunkGdn2FwdGetWorkspaceSizeImpl(') == 2
    calls = re.findall(r'l0op::(Chunk\w+)\s*\(', source)
    assert calls and set(calls) == {'ChunkGdn2Fwd'}, calls
    assert re.search(r'\b12,\s*e,\s*useBoundedGate\)', source), 'generic path lost'
    assert re.search(r'\b11,\s*e,\s*useBoundedGate,\s*stateVFirst\)', source), 'mixed path lost'
    assert 'aclrtGetSocName' in source and 'chunkSize==64' in source
    # The direct BSND/TND view is also used by asymmetric generic kernels.
    for name, heads, width in (('q', 'HK', 'D'), ('k', 'HK', 'D'), ('v', 'HV', 'V'),
                               ('g', 'HV', 'D'), ('bGate', 'HV', 'D'), ('wGate', 'HV', 'V')):
        view = f'{name}=Reshape({name},MakeShape({{B,S,{heads},{width}}}),e)'
        assert view in source, ('wrong direct input width / heads', name, view)
    kernel = (OP / 'chunk_gdn2_fwd/op_kernel/chunk_gdn2_fwd.cpp').read_text()
    assert 'GenericForward' in kernel and 'RunPrepare<' in kernel
    print('Both public entry points: only ChunkGdn2Fwd submitted; mixed and generic present.')


def check_events(path: Path, layer: Path) -> None:
    log = json.loads(path.read_text())
    assert log['returncode'] == 0, path
    files = [Path(e['path']).resolve() for e in log['events'] if e['path'].endswith('.o')]
    assert files and {p.parent.name for p in files} == {'chunk_gdn2_fwd'}, (path, files)
    assert all(p.is_relative_to(layer.resolve()) for p in files), files
    print(path.parent.name, 'fused only (custom operator loads):', sorted(set(p.name for p in files)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer', type=Path)
    parser.add_argument('--events', type=Path, nargs='+')
    args = parser.parse_args()
    check_source()
    if args.events:
        assert args.layer
        for event in args.events:
            check_events(event, args.layer)
