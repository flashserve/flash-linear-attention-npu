"""Run the public Stable wrapper on the exact materialized forward input."""
import argparse,json,time
from pathlib import Path
import torch
import torch_npu
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--device',type=int,default=0);p.add_argument('--noncontiguous',action='store_true');a=p.parse_args();d=a.directory
x=torch.load(d/'inputs.pt',weights_only=True);torch.npu.set_device(a.device)
kwargs={k:v for k,v in x.items() if k not in ['q','k','v','g','b_gate','w_gate']}
for name,value in list(kwargs.items()):
 if torch.is_tensor(value):kwargs[name]=value.to(f'npu:{a.device}')
inputs=[];strides={}
for i,name in enumerate(['q','k','v','g','b_gate','w_gate']):
 t=x[name].to(f'npu:{a.device}')
 if a.noncontiguous:
  factor=2+i%3;backing=torch.empty((*t.shape[:-1],t.shape[-1]*factor),dtype=t.dtype,device=t.device)
  view=backing[...,::factor];view.copy_(t);t=view
 inputs.append(t);strides[name]=list(t.stride())
B,S,HK,K=(x['q'].shape if x['layout']=='BSND' else x['q'].transpose(1,2).shape if x['layout']=='BNSD' else (1,*x['q'].shape) if x['layout']=='TND' else (1,*x['q'].transpose(0,1).shape))
packed=x['layout'] in ['TND','NTD'];qshape=(HK,S,K) if packed else (B,HK,S,K);rshape=(HK,S) if packed else (B,HK,S)
for name in ['q_hat_out','k_hat_out']:kwargs[name]=torch.empty(qshape,dtype=x['q'].dtype,device=f'npu:{a.device}')
for name in ['q_rstd_out','k_rstd_out']:kwargs[name]=torch.empty(rshape,dtype=torch.float32,device=f'npu:{a.device}')
kwargs.update(output_final_state=True,disable_recompute=True,return_intermediate_states=True)
torch.npu.synchronize();print('KERNEL_BEGIN stable_forward',flush=True);start=time.monotonic()
result=npu_chunk_gdn2_fwd(*inputs,**kwargs);torch.npu.synchronize();elapsed=time.monotonic()-start
print('KERNEL_DONE',elapsed,flush=True);assert len(result)==12 and result[11] is kwargs['initial_state']
names=['attn_out','final_state','gk','Aqk','Akk','w','u','qg','kg','v_new','h']
for name,value in zip(names,result):assert value is not None;torch.save(value.cpu(),d/f'{name}_dut.pt')
for name in ['q_hat','k_hat','q_rstd','k_rstd']:torch.save(kwargs[name+'_out'].cpu(),d/f'{name}_dut.pt')
torch.save(kwargs['initial_state'].cpu() if kwargs['initial_state'] is not None else None,d/'initial_state_after.pt')
report={'implementation_role':'ascendc_full_forward_stable','layout':x['layout'],'noncontiguous':a.noncontiguous,'input_strides':strides,'elapsed_seconds_including_first_call':elapsed,'return_slots':len(result),'initial_state_return_is_input':True}
(d/'stable_call_report.json').write_text(json.dumps(report,indent=2)+'\n')
