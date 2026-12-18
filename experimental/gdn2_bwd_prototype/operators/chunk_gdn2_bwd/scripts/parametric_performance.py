"""A3/A5 analytical model; missing rates remain null, never fabricated timings."""
from pathlib import Path
import argparse
import json
import math
from plan_model import normalize, BANK_BYTES as A3_BANK
from a5_model import BANK_BYTES as A5_BANK, resource_report

OP=Path(__file__).resolve().parents[1]
ARCHES={'atlas_a2_a3':dict(label='A3',h200_time_multiplier=2.0,bank=A3_BANK),
        'ascend950':dict(label='A5',h200_time_multiplier=1.0,bank=A5_BANK)}
RATE_KEYS=('cube_fp32_flops_per_s','vector_pair_exp_elements_per_s','gm_interface_bytes_per_s',
           'scan_forward_us_per_chunk','scan_backward_us_per_chunk')

def phase_flops(m,c=64,d=128,v=128):
    return {'P0':m*(2*c*c*d+2*c*c*v),'P1':m*4*c*d*v,
            'P2':m*(4*c*c*v+2*c*d*v),'P3':m*6*c*d*v,
            'P4':m*(4*c*d*v+4*c*c*v+4*c*c*d+4*c*c*c)}

def positive(value,label,zero=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (not zero and value==0):
        raise ValueError(f'{label} must be finite and {"nonnegative" if zero else "positive"}')

def evaluate(case,arch,profile,strategy,clusters,raw):
    cfg=ARCHES[arch]; m=case['chunk_head_tasks']
    persistent=case['phase_persistent_bytes' if strategy=='PHASE' else 'seq_persistent_bytes']
    extra=2*cfg['bank']*clusters+8192*clusters+(1024*m if raw else 0)
    phases=phase_flops(m)
    assert sum(phases.values())==case['gemm_flops_padded']
    cv=m*resource_report()['cv_payload_per_chunk_bytes'] if arch=='ascend950' else 0
    # This is a compulsory GM-interface-request floor for the selected materialized algorithm.
    # The six direct edges are transient and were never in this persistent floor; do NOT subtract twice.
    gm=case['api_residency_bytes']+2*persistent
    result=dict(case=case['id'],architecture=arch,strategy=strategy,resident_clusters=clusters,
      phase_cube_flops=phases,pair_exp_elements=case['pair_exp_elements'],
      gm_compulsory_request_bytes=gm,cv_direct_payload_bytes=cv,
      avoided_transient_gm_requests_vs_gm_path_bytes=2*cv,
      persistent_workspace_bytes=persistent,transient_and_raw_bytes=extra,
      user_workspace_bytes=persistent+extra,
      api_and_user_workspace_bytes=case['api_residency_bytes']+persistent+extra,
      omitted_memory='framework resident tensors, runtime system workspace, allocation fragmentation',
      h200_time_multiplier=cfg['h200_time_multiplier'],model_time_floor_us=None,
      target_us=None,verdict='PARAMETERS_PENDING')
    required=(*RATE_KEYS,*(['cv_l0c_to_ub_bytes_per_s'] if arch=='ascend950' else []))
    missing=[key for key in required if profile.get(key) is None]
    result['missing_parameters']=missing
    for key in required:
        if profile.get(key) is not None:positive(profile[key],key)
    for key in ('launch_us','barrier_us'):
        if profile.get(key) is not None:positive(profile[key],key,True)
    baseline=profile.get('h200_us',{}).get(str(case['id']))
    if baseline is not None:
        positive(baseline,'h200_us');result['target_us']=cfg['h200_time_multiplier']*baseline
    if missing:return result
    pc=profile['cube_fp32_flops_per_s']; pe=profile['vector_pair_exp_elements_per_s']
    tc={p:f/pc*1e6 for p,f in phases.items()}
    tv=case['pair_exp_elements']/pe*1e6
    tg=gm/profile['gm_interface_bytes_per_s']*1e6
    tcv=cv/profile['cv_l0c_to_ub_bytes_per_s']*1e6 if cv else 0.0
    chain=max(case['chunks_per_sequence'],default=0)*(profile['scan_forward_us_per_chunk']+profile['scan_backward_us_per_chunk'])
    if strategy=='PHASE':
        phase_compute=sum(tc[p] for p in ('P0','P1','P2','P3'))+max(tc['P4'],tv)
        fences=5
    else:
        phase_compute=tc['P0']+tc['P1']+max(tc['P2']+tc['P3']+tc['P4'],tv)
        fences=3
    overhead=(profile.get('launch_us') or 0)+fences*(profile.get('barrier_us') or 0)
    floor=max(sum(tc.values()),tv,tg,tcv,chain,phase_compute)+overhead
    result.update(resource_constraints_us=dict(cube=sum(tc.values()),vector_pair_exp_only=tv,
      gm_compulsory=tg,cv_direct=tcv,scan_chain=chain,phase_compute=phase_compute,launch_and_fences=overhead),
      model_time_floor_us=floor,rate_basis=profile.get('rate_basis','unspecified'),source=profile.get('source'))
    target=result['target_us']
    if target is None:result['verdict']='H200_BASELINE_PENDING'
    elif floor>target:
        result['verdict']='BELOW_DECLARED_BOUND' if profile.get('rate_basis')=='verified_upper_bounds' else 'BELOW_MODEL_ESTIMATE'
    else:result['verdict']='NOT_EXCLUDED_BY_MODEL; NOT_A_PERFORMANCE_PASS'
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rates',type=Path,help='two-architecture profile JSON; nulls remain pending')
    p.add_argument('--clusters',type=int,default=1,help='capacity illustration only; actual resident limit must be queried')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--output',type=Path,default=OP/'docs/evidence/parametric-performance.json')
    args=p.parse_args()
    if args.clusters<1:p.error('--clusters must be positive')
    profiles=json.loads(args.rates.read_text(encoding='utf-8')) if args.rates else {}
    unknown=set(profiles)-set(ARCHES)-{'schema_version','notes'}
    if unknown:p.error(f'unknown architecture keys: {sorted(unknown)}')
    cases=normalize(json.loads((OP/'docs/evidence/sow-table-raw.json').read_text(encoding='utf-8')))
    results=[evaluate(c,arch,profiles.get(arch,{}),strategy,args.clusters,args.raw)
             for arch in ARCHES for strategy in ('PHASE','SEQ') for c in cases]
    report=dict(schema_version=1,kind='parameterized design model; no hardware measurements',
      cluster_count_is_user_parameter=True,results=results,
      cautions=['Verified upper-bound verdict requires externally substantiated rates and chain minima.',
       'Measured effective rates produce an estimate, not a rigorous impossibility proof.',
       'Vector non-exp instructions, detailed per-stage DAG, cache misses, register spills and RAW reduction can increase time.',
       'The GM term models interface requests, not physical HBM bytes.',
       'P=1 default is a capacity example, not the target SKU core count; rates must match admitted P.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'configurations':len(results),'architectures':list(ARCHES),
                      'parameterized_only':all(r['model_time_floor_us'] is None for r in results)},ensure_ascii=False))

if __name__=='__main__':main()
