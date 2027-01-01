# SPDX-License-Identifier: BSD-3-Clause
"""Supplementary model alignment sweep, never counted toward the 10,000."""
from pathlib import Path
import json
import sys
from copy import deepcopy

src=json.loads(Path(sys.argv[1]).read_text())
extra=[]
for i,d in enumerate((-32,-16,-15,-7,-1,0,1,7,15,16,32)):
    for z in range(1+(d%2==0)):
        row=deepcopy(src[i])
        cfg=json.loads(row['inputs'][2]['range_values'])
        t=2048+d
        n=10000+len(extra)
        cfg.update(case_id=n,seed=110951+n,h=2,hv=4,cp=2,t=t,partition='zigzag' if z else 'contiguous',
                   layout='BSND',mode='plain',initial=0,edges=[0,2*t])
        row['inputs'][2]['range_values']=json.dumps(cfg,separators=(',',':'))
        row.update(id=n,default_seed=cfg['seed'])
        extra.append(row)
Path(sys.argv[2]).write_text(json.dumps(extra))