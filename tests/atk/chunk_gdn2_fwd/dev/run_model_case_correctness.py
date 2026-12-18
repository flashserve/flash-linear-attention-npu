"""Run the 27 retained GDN2 model cases against pinned FLA and CPU FP64 references.

Inputs are regenerated from their retained case-index seeds. The runner records
input hashes, DUT/reference outputs, and CT L1 reports. It is a correctness run,
not a performance benchmark.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
DEV = Path(__file__).resolve().parent
PINNED = Path(os.environ.get(
    'GDN2_FLA_ROOT',
    '/home/liufujiang/workspace/GDN2/fla-org/flash-linear-attention-b0de6fc886300ef99b019591cd67abca3f77527b'))
REFERENCE_DEPS = Path(os.environ.get(
    'GDN2_REFERENCE_DEPS',
    '/home/liufujiang/workspace/GDN2/fla-org/gdn2-reference-deps'))
COMMIT = 'b0de6fc886300ef99b019591cd67abca3f77527b'


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(-1).view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def generate(case, index, torch):
    torch.manual_seed(20261119 + index)
    H, D = int(case['head_num']), 128
    T = int(case['total_tokens'])
    if case['mode'] == 'dense':
        B, S = int(case['physical_batch_size']), int(case['sequence_length'])
        shape = (B, S, H, D)
        cu = None
    else:
        B, S = 1, T
        shape = (T, H, D)
        cu = list(map(int, case['cu_seqlens']))
    dtype = torch.bfloat16
    q = torch.nn.functional.normalize(torch.randn(shape), dim=-1).to(dtype)
    k = torch.nn.functional.normalize(torch.randn(shape), dim=-1).to(dtype)
    v = (torch.randn(shape) * 0.2).to(dtype)
    # The retained performance profile exercises raw-g activation and direct
    # FP32 erase/write gates, matching the fixed FLA semantic path.
    g = torch.randn(shape, dtype=torch.float32) * 0.3 - 2.0
    b_gate = torch.rand(shape, dtype=torch.float32)
    w_gate = torch.rand(shape, dtype=torch.float32)
    A_log = torch.randn(H, dtype=torch.float32) * 0.1 - 1.0
    dt_bias = torch.randn(H * D, dtype=torch.float32) * 0.05
    return dict(q=q, k=k, v=v, g=g, b_gate=b_gate, w_gate=w_gate,
                A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
                layout='BSND' if cu is None else 'TND', chunk_size=64,
                scale=D ** -0.5, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True, use_qk_l2norm_in_kernel=False,
                state_v_first=True, use_exp2=True, initial_state=None)


def chunk_reference_segmented(reference_fn, data, *, segment_tokens=2048,
                              segment_batch_size=2):
    """Run the independent FP64 CPU oracle in chunk-aligned token segments.

    The oracle's WY chunks are 64 tokens wide. Segment boundaries are required
    to align to that size; the FP64 final state from each segment seeds the
    next one, so the mathematical recurrence is unchanged. Only the two
    outputs retained by this runner are kept, serialized as FP32 as in the
    unsegmented path.
    """
    import gc
    import torch

    if segment_tokens < 64 or segment_tokens % 64:
        raise ValueError('segment_tokens must be a positive multiple of 64')
    if segment_batch_size < 1:
        raise ValueError('segment_batch_size must be positive')
    if data['layout'] != 'BSND' and data['layout'] != 'TND':
        raise ValueError(f"segmented CPU reference does not support layout {data['layout']}")

    names = ('q', 'k', 'v', 'g', 'b_gate', 'w_gate')
    out = torch.empty(data['v'].shape, dtype=torch.float32)
    if data['cu_seqlens'] is None:
        batch_size = data['q'].shape[0]
        seq_len = data['q'].shape[1]
        final_states = []
        for batch_start in range(0, batch_size, segment_batch_size):
            batch_stop = min(batch_start + segment_batch_size, batch_size)
            state = data.get('initial_state')
            if state is not None:
                state = state[batch_start:batch_stop]
            for start in range(0, seq_len, segment_tokens):
                stop = min(start + segment_tokens, seq_len)
                part = dict(data)
                for name in names:
                    part[name] = data[name][batch_start:batch_stop, start:stop]
                part['initial_state'] = state
                cpu = reference_fn(**part)
                out[batch_start:batch_stop, start:stop] = cpu[0].float()
                state = cpu[1]
                del cpu, part
                gc.collect()
            final_states.append(state)
        return out, torch.cat(final_states, dim=0).float()

    boundaries = [int(x) for x in data['cu_seqlens']]
    final_states = []
    for sequence, (seq_start, seq_stop) in enumerate(zip(boundaries, boundaries[1:])):
        state = None
        if data.get('initial_state') is not None:
            state = data['initial_state'][sequence:sequence + 1]
        if seq_start == seq_stop:
            heads, key_dim = data['q'].shape[1:]
            value_dim = data['v'].shape[-1]
            state_shape = ((heads, value_dim, key_dim) if data['state_v_first']
                           else (heads, key_dim, value_dim))
            if state is None:
                state = torch.zeros((1, *state_shape), dtype=torch.float64)
            final_states.append(state)
            continue
        for start in range(seq_start, seq_stop, segment_tokens):
            stop = min(start + segment_tokens, seq_stop)
            part = dict(data)
            for name in names:
                part[name] = data[name][start:stop]
            part['cu_seqlens'] = [0, stop - start]
            part['initial_state'] = state
            cpu = reference_fn(**part)
            out[start:stop] = cpu[0].float()
            state = cpu[1]
            del cpu, part
            gc.collect()
        final_states.append(state)
    return out, torch.cat(final_states, dim=0).float()


def case_worker(case, index, out, device, *, fla_root, reference_deps, dut_only=False):
    os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
    os.environ.setdefault('TRITON_ALL_BLOCKS_PARALLEL', '1')
    sys.path.insert(0, str(ROOT / 'tests/atk/chunk_gdn2_fwd/scripts'))
    # Three case workers run concurrently on this 640-core host. Leave a small
    # reserve for the OS/runtime while allowing CPU FP64 references to scale
    # across nearly all available cores.
    cpu_threads = min(208, max(4, (os.cpu_count() or 4) // int(os.environ.get('GDN2_CPU_WORKERS', '3')) - 5))
    os.environ['OMP_NUM_THREADS'] = str(cpu_threads)
    os.environ['MKL_NUM_THREADS'] = str(cpu_threads)
    import torch
    import torch_npu  # noqa
    from cpu_reference import chunk_reference
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(1)
    torch.npu.set_device(device)
    cpu_ref_segment_tokens = int(os.environ.get('GDN2_CPU_REF_SEGMENT_TOKENS', '0'))
    cpu_ref_segment_batch_size = int(os.environ.get('GDN2_CPU_REF_SEGMENT_BATCH_SIZE', '2'))
    if importlib.metadata.version('ct-tool') != '0.6.1':
        raise RuntimeError('This run is pinned to CT 0.6.1')
    if not dut_only:
        if not fla_root.is_dir():
            raise FileNotFoundError(f'Pinned FLA checkout not found: {fla_root}')
        if not reference_deps.is_dir():
            raise FileNotFoundError(f'FLA reference dependencies not found: {reference_deps}')
        import subprocess
        fla_commit = subprocess.run(
            ['git', '-C', str(fla_root), 'rev-parse', 'HEAD'],
            check=True, text=True, capture_output=True).stdout.strip()
        if fla_commit != COMMIT:
            raise RuntimeError(f'FLA checkout must be {COMMIT}, got {fla_commit}')
    sys.path.insert(0, str(fla_root))
    sys.path.insert(0, str(reference_deps))
    if not dut_only:
        module = importlib.import_module('fla.ops.gdn2.chunk_fwd')
        expected_fla_entry = (fla_root / 'fla/ops/gdn2/chunk_fwd.py').resolve()
        if Path(inspect.getfile(module.chunk_gdn2_fwd)).resolve() != expected_fla_entry:
            raise RuntimeError('FLA import did not resolve to the pinned checkout')
        fwd_h = importlib.import_module('fla.ops.common.backends.triton_ascend.chunk_delta_h')
        from triton.backends.ascend.compiler import NPUOptions
        if 'enable_ubuf_saving' not in NPUOptions.__dataclass_fields__:
            fwd_h._FWD_H_COMPILE.pop('enable_ubuf_saving', None)
        # Keep the formula, use the compiler-supported scheduling setting already
        # used by the established A3 reference workflow.
        fwd_h._FWD_H_COMPILE['unit_flag'] = False

    data = generate(case, index, torch)
    out.mkdir(parents=True, exist_ok=True)
    input_hashes = {name: digest(data[name]) for name in ('q', 'k', 'v', 'g', 'b_gate', 'w_gate', 'A_log', 'dt_bias')}
    metadata = {
        'case_id': case['id'], 'source_case_id': case['source_case_id'],
        'seed': 20261119 + index, 'inputs_sha256': input_hashes,
        'mode': case['mode'], 'shape': list(data['q'].shape),
        'dtype': 'bfloat16', 'gate_dtype': 'float32', 'K': 128, 'V': 128,
        'chunk_size': 64, 'cu_seqlens': data['cu_seqlens'],
        'call_options': {k: v for k, v in data.items() if k not in ('q','k','v','g','b_gate','w_gate','A_log','dt_bias','initial_state','cu_seqlens')},
        'fla_commit': None if dut_only else COMMIT,
        'fla_root': str(fla_root.resolve()),
        'reference_deps': str(reference_deps.resolve()),
        'fla_adaptations': ['omit unsupported enable_ubuf_saving', 'unit_flag=False as in prior A3 reference runner',
                            'TRITON_ALL_BLOCKS_PARALLEL=1 for large-grid compatibility'],
        'device': device, 'device_name': torch.npu.get_device_name(device),
        'cpu_threads_per_worker': cpu_threads,
        'cpu_reference_segment_tokens': cpu_ref_segment_tokens or None,
        'cpu_reference_segment_batch_size': cpu_ref_segment_batch_size if cpu_ref_segment_tokens else None,
        'ct_version': '0.6.1', 'reference': 'fixed FLA Triton Ascend + independent CPU FP64 chunk/WY',
        'scope': 'retained 27-case correctness run; timing fields are diagnostic only, not performance results or formal ATK',
    }
    (out / 'case_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')

    gt_o_path = out / 'attn_out_cpu_fp64.pt'
    gt_s_path = out / 'final_state_cpu_fp64.pt'
    if gt_o_path.exists() and gt_s_path.exists():
        print(f"[{case['id']}] reusing saved independent CPU reference", flush=True)
    else:
        if cpu_ref_segment_tokens:
            gt_o, gt_s = chunk_reference_segmented(
                chunk_reference, data, segment_tokens=cpu_ref_segment_tokens,
                segment_batch_size=cpu_ref_segment_batch_size)
        else:
            cpu = chunk_reference(**data)
            gt_o = cpu[0].contiguous()
            gt_s = cpu[1].contiguous()
            del cpu
        # Compute the oracle in FP64, then serialize FP32 to retain all cases
        # without exceeding the available filesystem capacity.
        torch.save(gt_o.float(), gt_o_path)
        torch.save(gt_s.float(), gt_s_path)
        del gt_o, gt_s

    q,k,v,g,b,w = [data[n].to(f'npu:{device}') for n in ('q','k','v','g','b_gate','w_gate')]
    cu = data['cu_seqlens']
    cu_npu = None if cu is None else torch.tensor(cu, dtype=torch.int64, device=f'npu:{device}')
    kwargs = {k: data[k] for k in ('scale','chunk_size','safe_gate','lower_bound','use_gate_in_kernel','state_v_first')}
    kwargs.update(A_log=data['A_log'].to(f'npu:{device}'),
                  dt_bias=data['dt_bias'].to(f'npu:{device}'))
    common_kwargs = dict(kwargs, layout=data['layout'], chunk_size=64,
                         use_qk_l2norm_in_kernel=False, use_exp2=True,
                         cu_seqlens=cu_npu, output_final_state=True,
                         disable_recompute=False, return_intermediate_states=False)
    fla_kwargs = dict(kwargs, output_final_state=True, cu_seqlens=cu_npu,
                      cu_seqlens_cpu=None if cu is None else torch.tensor(cu, dtype=torch.int64),
                      chunk_size=64)
    if cu is None:
        fla_q, fla_k, fla_v, fla_g, fla_b, fla_w = q,k,v,g,b,w
    else:
        fla_q, fla_k, fla_v, fla_g, fla_b, fla_w = [t.unsqueeze(0) for t in (q,k,v,g,b,w)]
    print(f"[{case['id']}] CPU reference ready; waiting for device lock {device}", flush=True)
    with open(f'/tmp/gdn2_model_case_device_{device}.lock', 'w') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        fla_elapsed = None
        if not dut_only:
            print(f"[{case['id']}] starting pinned FLA", flush=True)
            start = time.monotonic()
            fla = module.chunk_gdn2_fwd(fla_q,fla_k,fla_v,fla_g,fla_b,fla_w,
                                        initial_state=None, **fla_kwargs)
            torch.npu.synchronize()
            fla_elapsed = time.monotonic() - start
            fla_attn_out = fla[0]
            # Packed inputs are temporarily expanded to [1,T,H,D] for this FLA
            # backend; its output retains that leading dimension while the public
            # packed DUT and CPU reference return [T,H,D].
            if cu is not None:
                fla_attn_out = fla_attn_out.squeeze(0)
            torch.save(fla_attn_out.cpu(), out / 'attn_out_fla.pt')
            torch.save(fla[1].cpu(), out / 'final_state_fla.pt')
            del fla
            del fla_attn_out
            gc.collect()
            torch.npu.empty_cache()
            print(f"[{case['id']}] FLA done ({fla_elapsed:.1f}s); starting Stable DUT", flush=True)
        else:
            print(f"[{case['id']}] skipping FLA; running DUT in a clean process", flush=True)
        from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd
        start = time.monotonic()
        dut = npu_chunk_gdn2_fwd(q,k,v,g,b,w,**common_kwargs)
        torch.npu.synchronize()
        dut_elapsed = time.monotonic() - start
        torch.save(dut[0].cpu(), out / 'attn_out_dut.pt')
        torch.save(dut[1].cpu(), out / 'final_state_dut.pt')
        del dut
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    del q,k,v,g,b,w
    report = {'case_id':case['id'], 'fla_seconds':fla_elapsed, 'dut_seconds':dut_elapsed,
              'success':None, 'scope':'raw execution complete; CT dual pending'}
    (out/'execution_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report), flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',type=int,default=4)
    p.add_argument('--devices',type=str,help='comma-separated idle NPU IDs, one case per device at a time')
    p.add_argument('--fla-root',type=Path,default=PINNED,
                   help='checkout of the pinned FLA commit (or set GDN2_FLA_ROOT)')
    p.add_argument('--reference-deps',type=Path,default=REFERENCE_DEPS,
                   help='directory containing the pinned FLA reference dependencies (or set GDN2_REFERENCE_DEPS)')
    p.add_argument('--case-index',type=int)
    p.add_argument('--worker',action='store_true')
    p.add_argument('--case-id')
    p.add_argument('--dut-only',action='store_true',help='skip FLA and run only the Stable DUT')
    a=p.parse_args()
    cases=json.loads((ROOT/'tests/atk/chunk_gdn2_fwd/model_cases.json').read_text())['cases']
    expected_ids=[f'sow_{index:02d}' for index in range(1,28)]
    actual_ids=[case['id'] for case in cases]
    if actual_ids != expected_ids:
        raise RuntimeError(f'model_cases.json must contain exactly sow_01..sow_27 in order; got {actual_ids}')
    devices=[int(x) for x in a.devices.split(',')] if a.devices else [a.device]
    if not devices or len(set(devices))!=len(devices):
        raise ValueError('device list must be nonempty and unique')
    if a.worker:
        case=next(c for c in cases if c['id']==a.case_id)
        case_worker(case,cases.index(case),a.output_dir,a.device,
                    fla_root=a.fla_root,reference_deps=a.reference_deps,dut_only=a.dut_only)
        return
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        raise RuntimeError(f'Output directory must be new and empty: {a.output_dir}')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    selected=range(len(cases)) if a.case_index is None else [a.case_index]
    os.environ['GDN2_CPU_WORKERS'] = str(len(devices))
    summary={'devices':devices,'case_count_expected':len(selected),'cases':[],
             'acceptance':'CT 0.6.1 L1 vs independent CPU FP64 gt and pinned FLA bench',
             'fla_commit':COMMIT,'fla_root':str(a.fla_root.resolve()),
             'reference_deps':str(a.reference_deps.resolve()),
             'scope':'selected cases from the user-provided 27-case model_cases.json; correctness only, not performance or formal ATK'}
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    import concurrent.futures
    import subprocess
    import threading
    lock=threading.Lock()
    def run_one(index, device):
        case=cases[index]
        case_dir=a.output_dir/case['id']
        log=a.output_dir/(case['id']+'_execution.log')
        worker=[sys.executable,str(Path(__file__).resolve()),'--worker','--case-id',case['id'],
                '--output-dir',str(case_dir),'--device',str(device),
                '--fla-root',str(a.fla_root),'--reference-deps',str(a.reference_deps)]
        print(f"[{index+1}/{len(cases)}] {case['id']} device={device} {case['mode']} tokens={case['total_tokens']} heads={case['head_num']}",flush=True)
        with log.open('w') as stream:
            proc=subprocess.run(worker,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        item={'case_id':case['id'],'mode':case['mode'],'total_tokens':case['total_tokens'],
              'heads':case['head_num'],'device':device,'execution_returncode':proc.returncode,
              'execution_log':log.name}
        if proc.returncode==0:
            for name in ('attn_out','final_state'):
                report=case_dir/(name+'_ct_l1.json')
                logical_dtype = 'float32' if name == 'final_state' else 'bfloat16'
                compare=[sys.executable,str(ROOT/'tests/atk/chunk_gdn2_fwd/scripts/compare_l1.py'),
                         str(case_dir/(name+'_dut.pt')),str(case_dir/(name+'_cpu_fp64.pt')),
                         str(case_dir/(name+'_fla.pt')),'--dtype',logical_dtype,'--report',str(report)]
                proc2=subprocess.run(compare,cwd=ROOT,text=True,capture_output=True)
                if proc2.returncode not in (0,1):
                    raise RuntimeError(proc2.stdout+'\n'+proc2.stderr)
            checks={name:json.loads((case_dir/(name+'_ct_l1.json')).read_text())['result']['success']
                    for name in ('attn_out','final_state')}
            item.update(checks=checks,success=all(checks.values()))
        else:
            item.update(success=False,error='case worker failed; inspect execution log')
        with lock:
            summary['cases'].append(item)
            summary['cases'].sort(key=lambda x:next(i for i,c in enumerate(cases) if c['id']==x['case_id']))
            summary.update(cases_passed=sum(bool(x.get('success')) for x in summary['cases']),
                           cases_failed=sum(x.get('success') is False for x in summary['cases']),
                           cases_completed=len(summary['cases']))
            (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(item),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(run_one,index,devices[position%len(devices)])
                 for position,index in enumerate(selected)]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    summary['success']=len(summary['cases'])==len(selected) and all(x.get('success') for x in summary['cases'])
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    raise SystemExit(0 if summary['success'] else 1)

if __name__=='__main__': main()
