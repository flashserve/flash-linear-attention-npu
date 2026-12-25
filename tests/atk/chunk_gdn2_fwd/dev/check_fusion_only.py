"""Check the fused GDN2 source, and optionally a fresh installed wheel (--layer)."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OP = ROOT / 'fla/ops/ascendc/gdn2'


FUSED_SYMBOLS = {
    'aclnnChunkGdn2Fwd', 'aclnnChunkGdn2FwdGetWorkspaceSize',
    'aclnnChunkGdn2FwdV2', 'aclnnChunkGdn2FwdV2GetWorkspaceSize',
}


def check_source() -> None:
    fused = OP / 'chunk_gdn2_fwd'
    assert not (OP / 'chunk_gdn2_fwd_prepare').exists(), 'standalone Prepare operator still present'
    host = fused / 'op_host'
    cmake = (host / 'CMakeLists.txt').read_text()
    assert 'chunk_gdn2_fwd_prepare' not in cmake, 'filtered build still depends on standalone Prepare'
    for target, filename in (('tiling', 'chunk_gdn2_fwd_tiling.cpp'), ('opapi', 'op_api/aclnn_chunk_gdn2_fwd.cpp')):
        assert re.search(re.escape(filename) + r'\s+TARGET_DIRECTORY\s+\S+_' + target +
                         r'_obj\s+PROPERTIES\s+COMPILE_DEFINITIONS\s+GDN2_ENABLE_A3_MIXED', cmake), target
    for path in fused.rglob('*'):
        if path.suffix in ('.h', '.cpp'):
            text = path.read_text()
            assert 'chunk_gdn2_fwd_prepare/' not in text and 'aclnnChunkGdn2FwdPrepare' not in text, path
            assert not re.search(r'\bChunkGdn2FwdPrepare\b|\bchunk_gdn2_fwd_prepare\s*\(', text), path
    source = (host / 'op_api/aclnn_chunk_gdn2_fwd.cpp').read_text()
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


def check_artifacts(vendor: Path, symbols: set[str]) -> None:
    # Private Prepare headers are legitimate. A separate op, launcher or ABI is not.
    assert {s for s in symbols if s.startswith('aclnnChunkGdn2Fwd')} == FUSED_SYMBOLS
    assert list(vendor.rglob('aclnn_chunk_gdn2_fwd.h')), 'missing fused ACLNN header'
    assert list(vendor.glob('**/chunk_gdn2_fwd/ChunkGdn2Fwd_*.o')), 'missing fused kernel'
    retired = re.compile(r'ChunkGdn2FwdPrepare|\bchunk_gdn2_fwd_prepare\b')
    for path in vendor.rglob('*'):
        assert not retired.search(path.name) and path.name != 'aclnn_chunk_gdn2_fwd_prepare.h', path
        if path.suffix == '.json':
            assert not retired.search(path.read_text()), path


def check_layer(layer: Path) -> None:
    vendor = layer / 'fla_npu/opp/vendors/fla_npu_transformer'
    lib = vendor / 'op_api/lib/libcust_opapi.so'
    output = subprocess.check_output(['nm', '-D', '--defined-only', str(lib)], text=True)
    check_artifacts(vendor, {line.split()[-1].split('@')[0] for line in output.splitlines() if line.strip()})
    print('GDN2 fused kernel and both ACLNN ABIs present; no standalone Prepare artifacts.')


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
    if args.layer:
        check_layer(args.layer)
    if args.events:
        assert args.layer
        for event in args.events:
            check_events(event, args.layer)
