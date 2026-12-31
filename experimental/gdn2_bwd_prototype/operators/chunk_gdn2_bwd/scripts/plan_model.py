"""Reproducible shape, allocation and work model. No invented device timings."""
from pathlib import Path
import json
import re
import argparse

OP = Path(__file__).resolve().parents[1]
C = 64
DK = DV = 128
# Unique bank regions; sizes include full physical tails. KiB, half-open.
REGIONS = {
    'E': (0,32), 'Z': (32,64), 'Qg': (64,96), 'Kt': (96,128),
    'dO32': (128,160), 'RS': (160,192), 'state_base': (192,256),
    'state_update': (256,320), 'Qstate': (320,384), 'Ystate': (384,448),
    'interR': (448,480), 'dY': (480,512), 'dZ': (512,544), 'E0': (544,576),
    'dAwrite': (576,592), 'dAerase': (592,608), 'dA': (608,624),
    'J': (624,640), 'D': (640,656), 'F': (656,688),
    'X_local': (688,704), 'Q0_local': (704,736), 'dR_local': (736,768),
    'dSnext_local': (768,832), 'dG': (832,864), 'tail_partials': (864,865),
    'A32': (865,881), 'G': (881,913),
}
BANK_BYTES = 960*1024

def normalize(rows):
    result=[]
    for row in rows[1:]:
        case_id,batch,text,heads,nc=row
        i,b,h=int(case_id),int(batch),int(heads)
        issues=[]; assumption=None
        if i<=20:
            lengths=[int(text)]*b
            if (lengths[0]+63)//64 != int(nc):
                issues.append('source num_chunk inconsistent with ceil(sequence_length/64)')
        elif i<=24:
            step={21:64,22:64,23:512,24:2048}[i]
            lengths=list(range(step,step*b+1,step))
            assumption='Interpret arithmetic progression as per-sequence lengths (not cumulative offsets).'
        else:
            nums=[int(x) for x in re.findall(r'\d+',text[text.index('['):])]
            if i==25:
                lengths=nums
                assumption='Five explicitly listed lengths; source batch_size=6 is unresolved.'
            else:
                assert nums[0]==0 and all(y>=x for x,y in zip(nums,nums[1:]))
                lengths=[y-x for x,y in zip(nums,nums[1:])]
                assumption='Leading zero and monotonic list interpreted as cu_seqlens.'
            if len(lengths)!=b:
                issues.append(f'source batch_size={b}; explicit list implies {len(lengths)} sequences')
            issues.append('source num_chunk is not used as a device offset')
        chunks=[(l+63)//64 for l in lengths]
        m=sum(chunks)*h; n=sum(lengths)*h; padded=m*C
        seq_ws=4*m*(C*DK+C*DV+DK*DV)
        phase_ws=seq_ws+4*m*(C*C+C*DK+C*DV+DK*DV)
        # BF16 q,k,v,b,wg,dO,A,Aqk, FP32 g/states/rstd and outputs as api.md.
        api_bytes=(20*DK+10*DV+8)*n+4*m*C*C+12*len(lengths)*h*DK*DV
        active=[min(C,l-start) for l in lengths for start in range(0,l,C)]
        flops=lambda c:6*c*c*DK+10*c*c*DV+16*c*DK*DV+4*c*c*c
        flops_valid=sum(flops(c) for c in active)*h
        flops_padded=m*flops(C)
        pair_exps=h*sum((2*c*(c+1)//2)*DK for c in active)
        result.append(dict(id=i,raw=dict(zip(rows[0],row)),layout='BTHD' if i<=20 else 'THD',
             interpretation=assumption,issues=issues,sequence_lengths=lengths,batch=len(lengths),heads=h,
             valid_token_heads=n,chunk_head_tasks=m,padded_token_heads=padded,
             chunks_per_sequence=chunks,seq_persistent_bytes=seq_ws,phase_persistent_bytes=phase_ws,
             api_residency_bytes=api_bytes,gemm_flops_valid=flops_valid,gemm_flops_padded=flops_padded,
             pair_exp_elements=pair_exps,
             gm_mandatory_bytes=api_bytes+2*phase_ws))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rates',type=Path,help='JSON with measured device rates and H200 baseline; see performance-model.md')
    args=parser.parse_args()
    rows=json.loads((OP/'docs/evidence/sow-table-raw.json').read_text(encoding='utf-8'))
    cases=normalize(rows)
    (OP/'cases').mkdir(exist_ok=True)
    (OP/'cases/model-cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    intervals=sorted(REGIONS.values())
    assert all(x[1]<=y[0] for x,y in zip(intervals,intervals[1:]))
    assert max(b for a,b in intervals)*1024<=BANK_BYTES
    # Actual allocated L0 addresses use 32 KiB strides from the pinned CATLASS source.
    capacities={'UB':192,'L1':512,'L0A':64,'L0B':64,'L0C':128}
    used={'UB':184,'L1':64,'L0A':64,'L0B':64,'L0C':16}
    assert all(used[k]<=capacities[k] for k in used)
    report=dict(kind='static model, not a device measurement',bank_bytes=BANK_BYTES,
                bank_regions_KiB=REGIONS,per_unit_capacity_KiB=capacities,
                per_unit_reserved_or_live_KiB=used,model_case_count=len(cases),
                metadata_issue_cases=[c['id'] for c in cases if c['issues']],
                pending=['A3 exact SoC/CANN and resident MIX block limit','H200 per-case full-boundary baseline',
                         'device FP32/exp/GM rates','hardware events/global fence microprobe'])
    if args.rates:
        rates=json.loads(args.rates.read_text(encoding='utf-8'))
        required=('cube_fp32_flops_per_s','vector_exp_elements_per_s','gm_bytes_per_s','scan_chain_us_per_chunk','h200_us')
        if any(k not in rates for k in required): raise ValueError(f'rates needs {required}')
        if any(rates[k]<=0 for k in required[:-1]): raise ValueError('rates must be positive')
        bounds=[]
        for c in cases:
            cube=c['gemm_flops_padded']/rates[required[0]]*1e6
            vector=c['pair_exp_elements']/rates[required[1]]*1e6
            gm=c['gm_mandatory_bytes']/rates[required[2]]*1e6
            chain=max(c['chunks_per_sequence'],default=0)*rates[required[3]]
            target=2*rates['h200_us'][str(c['id'])]
            lower=max(cube,vector,gm,chain)
            bounds.append(dict(case=c['id'],cube_us=cube,vector_exp_only_us=vector,gm_compulsory_us=gm,
                chain_us=chain,lower_bound_us=lower,target_us=target,
                verdict='target below bound' if target<lower else 'not excluded by lower bound; requires full DAG/sampling'))
        report['bounds']=bounds
    (OP/'docs/evidence/resource-model.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 模型用例与元数据决策','',
      '原始 DOCX 表格保存在 evidence/sow-table-raw.json；cases/model-cases.json 同时保留原值、解释与派生量。',
      '本表是方案算量与内存模型，不表示 27 组模型已在 CPU/NPU 执行。21–27 的变长解释是显式设计假设，验收前应与业务数据核对。',
      '容量仅列持久区；另加 2×960 KiB×resident_clusters、同步账本、可选 raw 参数 partial。API 包含输入和最终输出，按 BF16 主配置及两个 norm rstd/两个状态张量估算。','',
      '| ID | 实际 B/H | 有效 token×head | chunk×head | PHASE GiB | SEQ GiB | API GiB | padded GEMM GFLOP | 说明 |',
      '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for c in cases:
        note='；'.join(c['issues']) or ('变长解释见 manifest' if c['interpretation'] else '一致')
        lines.append(f"| {c['id']} | {c['batch']}/{c['heads']} | {c['valid_token_heads']} | {c['chunk_head_tasks']} | {c['phase_persistent_bytes']/2**30:.4f} | {c['seq_persistent_bytes']/2**30:.4f} | {c['api_residency_bytes']/2**30:.4f} | {c['gemm_flops_padded']/1e9:.3f} | {note} |")
    (OP/'docs/cases.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'cases':len(cases),'issue_cases':report['metadata_issue_cases'],
                      'case26_B':cases[25]['batch'],'case27_B':cases[26]['batch'],
                      'main_phase_GiB':cases[2]['phase_persistent_bytes']/2**30,
                      'main_seq_GiB':cases[2]['seq_persistent_bytes']/2**30},ensure_ascii=False))

if __name__=='__main__':main()
