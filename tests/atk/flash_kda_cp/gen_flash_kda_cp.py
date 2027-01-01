# SPDX-License-Identifier: BSD-3-Clause
"""L1 collective shapes. The ATK markers only determine the execution device."""
import json
import random

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


def spec(i):
    rng = random.Random(19730131 + i)
    cp = 2 if i < 9000 else 4 if i < 9800 else 8 if i < 9960 else 16
    dist = ['tiny_uniform'] + ['uniform']*3 + ['normal']*4 + ['outlier']*2
    # Coprime permutation gives exact proportions even after sharding.
    profile = dist[((i * 1877 + 13) % 10000) // 1000]
    z = bool(rng.randrange(2))
    anchors = [1,2,3,4,7,8,15,16,17,24,31,32,33,48,63,64,65,127,128,129,
               255,256,257,511,512,513,1023,1024,1025,4095,4096,4097,
               16383,16384,16385,32767,32768,32769,65535,65536,65537]
    lengths = anchors[:20] + list(range(1,49)) + [61,62,63,64,65,66,95,96,97,127,128,129]
    t = rng.choice(lengths)
    if i % 17 == 4:
        t = rng.randrange(1, 265)
    hv = rng.choice([1,1,1,2,2,3,4,4,5,8])
    mode = rng.choice(['plain','plain','final','h','recompute','both','full'])
    if 80 <= i < 80 + len(anchors):
        t, z, hv, mode = anchors[i-80], False, 1, 'plain'
    if 130 <= i < 258:
        hv, t, mode = i-129, rng.choice([1,2,3,4,7]), 'plain'
    if i < 10:
        t, z, hv, mode = (8,16,32,64,65,130,130,63,16,4)[i], i in (1,3,5,6,8), 2, ('plain','h','recompute','full','both','full','plain','final','full','plain')[i]
    if z:
        t += t % 2
    if cp >= 8:
        hv, t = rng.choice([1,2,4]), rng.choice([4,8,14,16,32,64])
    h = rng.choice([j for j in range(1,hv+1) if hv%j==0])
    length = t*cp
    kind = rng.randrange(6)
    edges = [0,length]
    if kind == 1 or t >= 1023:
        edges = [0,length//2,length]
    elif kind == 2 and t > 2:
        edges = sorted(set([0,1,t-1,t+1,length-1,length]))
    elif kind == 3:
        edges = [0]+sorted(rng.sample(range(1,length), min(length-1,rng.randint(1,5))))+[length]
    elif kind == 4:
        edges = list(range(0,length,t))+[length]
    elif kind == 5 and t > 1:
        edges = [0,t-1,length]
    if i in (5,6) or (i >= 258 and i % 71 == 10 and cp == 2):
        count = [63,64,65,127,128,129,255,256,257,512,1024][(i//71)%11] if i>6 else 65
        t, hv, h, mode = 2*(count+1), 1, 1, ('plain' if count>=127 else mode)
        edges = list(range(count-int(z)))+[cp*t]
    full = mode == 'full'
    gate = rng.choice(['safe','safe','safe','external','softplus'])
    return dict(case_id=i,seed=110951+i,cp=cp,partition='zigzag' if z else 'contiguous',
                layout=rng.choice(['BSND','BNSD','TND','NTD']),t=t,h=h,hv=hv,mode=mode,
                edges=edges,dist=profile,g_dtype=rng.choice(['bf16','fp32']),
                beta_dtype=rng.choice(['bf16','fp32']),norm=full or bool(rng.randrange(2)),
                sigmoid=full or bool(rng.randrange(2)),gate=gate,alpha=gate=='softplus' or (gate=='safe' and bool(rng.randrange(2))),
                bias=gate!='external' and bool(rng.randrange(2)),vk=bool(rng.randrange(2)),
                initial=t<512 and rng.choice([0,0,1,2]) or 0,strided=rng.randrange(8)==0,
                scale=rng.choice([128**-0.5,1.,0.125]),bound=rng.choice([-5.,-2.,-.5]),
                mean=rng.uniform(-100,100),std=rng.uniform(1,25))


@GENERATOR_REGISTRY.register("generator_flash_kda_cp")
class Generator(CaseGenerator):
    def after_case_config(self, case_config):
        cfg = spec(int(self.index)-1)
        case_config.id = cfg['case_id']
        case_config.default_seed = cfg['seed']
        for item in case_config.inputs:
            field = item[0] if isinstance(item, list) else item
            if field.name == 'case_spec':
                field.range_values = json.dumps(cfg,separators=(',',':'))
        return case_config
