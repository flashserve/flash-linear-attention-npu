# SPDX-License-Identifier: BSD-3-Clause
"""ATK bridge for collective execution. Each case covers all ranks."""
import atexit
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

HERE=Path(__file__).resolve().parent
sys.path.insert(0,os.environ.get('KCP_PLUGIN_DIR',str(HERE)))
from kcp_l1_math import calculate, generate, fields

POOL=[]
ROOT=Path(os.environ['KCP_RESULTS'])
ROOT.mkdir(parents=True,exist_ok=True)


@atexit.register
def close_pool():
    for proc,r in POOL:
        proc.stdin.close()
        os.close(r)
    for proc,r in POOL:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.terminate()
    POOL.clear()


def collective(c):
    p=c['cp']
    if len(POOL)!=p:
        close_pool()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port=sock.getsockname()[1]
        for pe in range(p):
            r,w=os.pipe()
            env=dict(os.environ,BOOTSTRAP=f'tcp://127.0.0.1:{port}',ASCEND_RT_VISIBLE_DEVICES=os.environ['KCP_DEVICES'])
            with (ROOT/f'worker_{pe}.log').open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-u',str(Path(os.environ['KCP_PLUGIN_DIR'])/'kcp_l1_worker.py'),str(pe),str(p),str(w)],
                                     stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,pass_fds=(w,),env=env,cwd=ROOT)
            os.close(w)
            POOL.append((proc,r))
    for proc,r in POOL:
        proc.stdin.write((json.dumps(c)+'\n').encode())
        proc.stdin.flush()
    results=[]
    for pe,(proc,r) in enumerate(POOL):
        if not select.select([r],[],[],900)[0] or os.read(r,1)!=b'1':
            raise RuntimeError(f'CP worker {pe} failed, inspect rank log')
        results.append(torch.load(ROOT/f'rank_{pe}.pt',map_location='cpu',weights_only=True))
    results.sort(key=lambda x:x['rank'])
    assert [x['rank'] for x in results]==list(range(p))
    assert len({x['signature'] for x in results})==1
    return [x.pop('outputs') for x in results],results


@register("executor_flash_kda_cp")
class FunctionApi(BaseApi):
    def __init__(self,task_result):
        super().__init__(task_result)
        self.tr=task_result
        self.truth=bool(task_result.is_benchmark_task)

    def __call__(self,input_data,with_output=False):
        raw=input_data.kwargs['case_spec']
        c=json.loads(raw) if isinstance(raw,(str,bytes)) else raw
        c['seed']=int(self.tr.case_config.id)+c['seed']+(int(os.environ['KCP_BATCH'])*1000003)
        idx=str(c['case_id'])+'_'+str(c['seed'])
        torch.set_num_threads(1)
        if self.device in ('npu','pyaclnn'):
            tag='dut'
            rows,meta=collective(c)
            sig=meta[0]['signature']
        elif self.device=='cpu':
            tag='gold' if self.truth else 'ref'
            x,opts,sig=generate(c)
            rows=calculate(c,x,opts,self.truth)
            meta=[]
        else:
            raise RuntimeError(self.device)
        path=ROOT/f'{idx}_{tag}.pt'
        torch.save(dict(outputs=rows,meta=meta,sig=sig),path.with_suffix(f'.{os.getpid()}.part'))
        path.with_suffix(f'.{os.getpid()}.part').replace(path)
        with (ROOT/'events.jsonl').open('a') as log:
            print(json.dumps([idx,tag,sig]),file=log)
        vals=tuple(torch.cat([x[k].reshape(-1) for x in rows]) for k in fields(c))
        if tag=='dut':
            vals=tuple(v.npu() for v in vals)
        return vals
