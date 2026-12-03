"""Prepare isolated GVA assets from the user's frozen CPU equations."""
from pathlib import Path
import json
import copy
import hashlib
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('--source',type=Path,default=Path('/home/yqw/worktool/work_tool/FLA_ATK/chunk_kda_bwd_finalize'))
parser.add_argument('--output',type=Path,required=True,help='A new directory; original assets must never be overwritten')
args=parser.parse_args()
src=args.source.resolve()
dst=args.output.resolve()
if dst==src or dst in src.parents or src in dst.parents:
    raise ValueError('Output must be separate from original assets')
if dst.exists():
    raise FileExistsError(f'Use a new output directory: {dst}')
dst.mkdir(exist_ok=True)
text = (src / 'executor_chunk_kda_bwd_finalize.py').read_text(encoding='utf-8')
start = text.index('"""Independent full Finalize equations')
end = text.index('\ndef run_npu(')
ref = text[start:end]
ref = ref.replace("    return data, cu if variable else [], chunks", """    axis = 0 if variable else 1
    for name in ('q', 'k', 'q_rstd', 'k_rstd'):
        if name in data:
            data[name] = data[name].narrow(axis, 0, spec['HK']).contiguous()
    data['raw_g'] = data['raw_g'].to(torch.bfloat16 if spec['raw_g_dtype'] == 'bf16' else torch.float32)
    return data, cu if variable else [], chunks""")
ref = ref.replace("    shape = data['q'].shape", "    shape = data['v'].shape")
ref = ref.replace("    out['dg'] =", "    out['dq'] = torch.empty_like(data['q'])\n    out['dk'] = torch.empty_like(data['k'])\n    sums = {n: torch.zeros_like(data[n[1:]], dtype=dtype) for n in ('dq', 'dk')}\n    out['dg'] =")
old = """            q, k, v, vn, ds, g, beta, aq, qr = [data[n][region].to(dtype) for n in
                ('q', 'k', 'v', 'v_new', 'dv_scan', 'gk', 'beta', 'dAqk', 'dq_raw')]"""
new = """            hk = head // (heads // spec['HK'])
            qregion = (hk, slice(first, first+rows)) if variable else (seq, hk, slice(first, first+rows))
            q, k = [data[n][qregion].to(dtype) for n in ('q', 'k')]
            v, vn, ds, g, beta, aq, qr = [data[n][region].to(dtype) for n in
                ('v', 'v_new', 'dv_scan', 'gk', 'beta', 'dAqk', 'dq_raw')]"""
assert old in ref
ref = ref.replace(old, new)
start = ref.index("            if spec['norm']:", ref.index('def reference'))
end = ref.index("            if spec['beta_mode']:", start)
ref = ref[:start] + "            sums['dq'][qregion] += dq\n            sums['dk'][qregion] += dk\n" + ref[end:]
ref = ref.replace("zip(('dq', 'dk', 'dv', 'db', 'dg'), (dq, dk, beta[:, None]*dvb, db, dg))", "zip(('dv', 'db', 'dg'), (beta[:, None]*dvb, db, dg))")
ref = ref.replace("    for n in ('dq', 'dk', 'dv', 'dg'):", """    for n in ('dq', 'dk'):
        value = sums[n]
        saved = data[n[1:]].to(dtype)
        if spec['norm']:
            value = (value - saved * (value * saved).sum(-1, keepdim=True)) * data[n[1:] + '_rstd'].to(dtype)[..., None]
        out[n] = round_bfloat16(value) if high_precision else value.bfloat16()
    for n in ('dq', 'dk', 'dv', 'dg'):""")
(dst / 'reference.py').write_text(ref, encoding='utf-8')
template = json.loads((src / 'atk_chunk_kda_bwd_finalize.json').read_text())[0]
cases = []
for i in range(200):
    ratio = 2 + i % 15
    hk = (1, 3, 2, 1)[(i // 15) % 4]
    t = (1,15,16,17,31,32,33,63,64,65,127,128,129)[(i * 7 + i // 15) % 13]
    variable = (i // 4) % 2 == 1
    layout = ('NTD', 'TND')[i % 2] if variable else ('BNSD','BSND','NTD','TND')[i % 4]
    b = 2 if layout in ('BNSD','BSND') and i % 3 == 0 else 1
    spec = dict(case_id=i, B=b, H=hk*ratio, HK=hk, HV=hk*ratio, ratio=ratio, T=t,
                lengths=[0,t//2,t-t//2,0] if variable else None,
                norm=bool((i//2)%2), beta_mode=0, output_layout=layout,
                lower_bound=-0.5, scale=128**-0.5, gate_mode='saturated' if i%17==0 else 'ordinary',
                beta_dtype=('bf16','fp32')[(i//15)%2], raw_g_dtype=('bf16','fp32')[(i//30)%2],
                rank=4 if layout in ('BNSD','BSND') else 3, metadata='explicit',
                expected_tiling_key=None, soc='A2/A3', seed=20261203+i)
    case = copy.deepcopy(template)
    case.update(id=i, name=f'finalize_gva_{i:03}', default_seed=spec['seed'],
                api_type='executor_chunk_kda_bwd_finalize_gva')
    for item in case['inputs']:
        if item['name']=='case_id': item['range_values']=i
        if item['name']=='case_spec': item['range_values']=json.dumps(spec, separators=(',',':'))
    cases.append(case)
(dst/'atk_chunk_kda_bwd_finalize_gva.json').write_text(json.dumps(cases,indent=2)+'\n')
perf=[]
for i,(t,lengths) in enumerate(((11264,None),(16384,[1024]*16))):
    case=copy.deepcopy(cases[0])
    spec=json.loads(next(x['range_values'] for x in case['inputs'] if x['name']=='case_spec'))
    spec.update(case_id=i,B=1,H=128,HK=16,HV=128,ratio=8,T=t,lengths=lengths,
                norm=False,raw_g_dtype='fp32',beta_dtype='fp32',rank=4 if lengths is None else 3,
                output_layout='BNSD' if lengths is None else 'NTD')
    case.update(id=i,name=f'finalize_gva_M{i}')
    for item in case['inputs']:
        if item['name']=='case_id': item['range_values']=i
        if item['name']=='case_spec': item['range_values']=json.dumps(spec,separators=(',',':'))
    perf.append(case)
(dst/'atk_chunk_kda_bwd_finalize_gva_perf.json').write_text(json.dumps(perf,indent=2)+'\n')
# Keep memory checks small while covering every grouped ratio and branch families.
mss=[copy.deepcopy(cases[i]) for i in list(range(15))+[31,47,63,79,95,111,127,143]]
(dst/'atk_chunk_kda_bwd_finalize_gva_mss.json').write_text(json.dumps(mss,indent=2)+'\n')
(dst/'original_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir() if p.is_file()},indent=2))
print(f'Generated {len(cases)} isolated GVA cases; max T=129, HK<=3, HV<=48')
