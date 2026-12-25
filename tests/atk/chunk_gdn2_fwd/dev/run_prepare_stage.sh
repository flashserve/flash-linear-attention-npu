#!/usr/bin/env bash
# Development checks only; full forward / fixed-FLA acceptance is separate.
set -euo pipefail
stage=${1:?Usage: run_prepare_stage.sh STOP_STAGE [CASE ...]}
shift
case "$stage" in 0|1|2|3|5|6|8) ;; *) echo 'Expected traced stop 0, 1, 2, 3, 5, 6 or 8 (normal stop 7 has no trace)' >&2; exit 2;; esac
: "${FLA_NPU_OP_API_LIB:?Source the installed vendor set_env.bash first}"
probe=${GDN2_PREPARE_PROBE:-/tmp/gdn2-prepare-probe}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
cd "$root"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
tag=${GDN2_RUN_TAG:-20261118}
if [ "$#" -eq 0 ]; then set -- identity norm_varlen softplus safe reuse; fi
for name in "$@"; do
 case_dir=tests/atk/chunk_gdn2_fwd/runs/${GDN2_RUN_PREFIX:-prepare_fp32_stage}${stage}_${name}_${tag}
 python - "$stage" "$name" "$case_dir" "${GDN2_PREPARE_SOURCE_PREFIX:-prepare_fp32_stage1}" <<'PY'
from pathlib import Path
import sys, shutil, hashlib
stage, name, output, prefix = sys.argv[1:]
source = Path(f'tests/atk/chunk_gdn2_fwd/runs/{prefix}_{name}_20261118')
d = Path(output); d.mkdir(exist_ok=True)
names = ['inputs.pt', 'input_manifest.json', 'meta.txt']
for sidecar in ['storage_dtype.txt','head_dim.txt']:
 if (source/sidecar).exists(): names.append(sidecar)
names += [p.name for p in source.glob('*.bin') if not p.stem.endswith('_dut')]
names += [f'{name}_{label}.pt' for name in ('q_hat','k_hat','q_rstd','k_rstd','gk') for label in ('gt','bench')]
for name in names: shutil.copyfile(source/name, d/name)
assert hashlib.sha256((d/'inputs.pt').read_bytes()).digest() == hashlib.sha256((source/'inputs.pt').read_bytes()).digest()
meta = (d/'meta.txt').read_text().split(); meta[8] = stage
(d/'meta.txt').write_text(' '.join(meta)+'\n')
PY
 timeout --signal=TERM --kill-after=5s 65s "$probe" "$FLA_NPU_OP_API_LIB" "$case_dir" "${GDN2_DEVICE:-0}" > "$case_dir/npu.log" 2>&1
 python tests/atk/chunk_gdn2_fwd/dev/check_prepare_stage.py "$stage" "$case_dir"
done
