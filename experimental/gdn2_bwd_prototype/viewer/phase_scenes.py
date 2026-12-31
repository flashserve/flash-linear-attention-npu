"""Dependency-safe P0-P3 illustrations, not a hardware timing simulator.

Times are synthetic. Cube bars include operand reads, MMAD and FIX completion;
Vector bars include input reads, compute and output MTE3 completion. A5 direct
edges alone are expanded to physical tiles and two separately acknowledged AIVs.
"""

PHASES = {
    0: (0, 1, '重算 Y/U'), 1: (2, 6, '正向状态递推'),
    2: (7, 8, '输出反向'), 3: (9, 13, '反向状态递推'),
}


class Pipeline:
    def __init__(self, arch, phase, stages):
        self.arch, self.phase, self.stages = arch, phase, stages
        self.jobs, self.works, self.transfers = {}, [], []

    def add(self, id, lane, duration, label, formula, deps=(), kinds=None,
            stage=None, work=None, signal=None, sync=None, **extra):
        assert id not in self.jobs
        self.jobs[id] = dict(id=id, lane=lane, duration=duration, label=label,
            formula=formula, deps=list(dict.fromkeys(deps)), depKinds=kinds or {},
            stage=stage, work=work, signal=signal,
            sync=sync or dict(wait='所有直接依赖的 READY / 本地完成条件',
                publish=signal['name'] if signal else '本任务完成',
                release='本地 reader / writer 全部完成后才允许复用'), **extra)
        return id

    def join(self, id, deps, label, formula, work=None, signal=None, kinds=None):
        return self.add(id, 'sync', .125, label, formula, deps, work=work,
                        signal=signal or dict(kind='ready', name=id+' READY'), kinds=kinds)

    def vector(self, w, si, deps, suffix='', formula=None, kinds=None):
        id = f'w{w}-S{si}{suffix}'
        text = formula or self.stages[si]['formula']
        text += '\n本框含输入搬运、Vector 计算和 MTE3 完成；先完成本地 pipe，再发布 GM_READY。'
        if self.arch == 'A3':
            return self.add(id, 'vector', 1, [f'w{w} · S{si}', suffix.strip('-') or 'GM READY'], text, deps,
                kinds=kinds, stage=f'S{si}', work=w, signal=dict(kind='ready', name=id+' GM_READY'))
        parts = [self.add(id+f'-v{v}', f'v{v}', 1+v*.125,
                 [f'w{w} · S{si}', f'AIV{v} '+suffix.strip('-')], text+'\n仅处理该 AIV 的拥有区；空半区仍参加汇合。',
                 deps, kinds=kinds, stage=f'S{si}', work=w,
                 signal=dict(kind='ready', name=id+f' AIV{v}_READY')) for v in range(2)]
        return self.join(id, parts, [f'w{w} · S{si}', '两 AIV 汇合'],
                         '等待两个 AIV 写入均完成；完整 GM 操作数才可供 Cube 读取。', work=w)

    def cube(self, w, si, deps, suffix='', formula=None, duration=2):
        id = f'w{w}-S{si}{suffix}'
        return self.add(id, 'cube', duration, [f'w{w} · S{si}', suffix.strip('-') or 'GM READY'],
            (formula or self.stages[si]['formula'])+'\n本框汇总 MTE2/MTE1/MMAD/FIX；GM 输出在 FIX 完成后发布 READY，输入须等最后读取后释放。',
            deps, stage=f'S{si}', work=w, signal=dict(kind='ready', name=id+' GM_READY'))

    def direct(self, w, producer, consumer, count, deps, consumer_deps, name):
        reads = []
        for tile in range(count):
            id = f'w{w}-S{producer}-t{tile}'
            consumers = [f'w{w}-S{consumer}-t{tile}-v{v}' for v in range(2)]
            self.add(id, 'cube', 1, [f'w{w} · S{producer}', f'{name} t{tile}'],
                self.stages[producer]['formula']+
                f'\n本任务仅计算 {name} 的 tile {tile}（共 {count} 块，坐标 M={tile//2}, N={tile%2}）：64×64 FP32；FIX 按 M 切为两个 32×64 半块，各 8 KiB。'
                '必须等待两个 AIV 的槽 FREE，再写 UB，FIX 完成后各自发布 READY。',
                deps, stage=f'S{producer}', work=w, directConsumers=consumers,
                tile=tile, output=name)
            for v, cid in enumerate(consumers):
                self.add(cid, f'v{v}', 1.25+v*.125,
                    [f'w{w} · S{consumer}', f't{tile} / AIV{v}'], self.stages[consumer]['formula']+
                    f'\n仅消费 {name} tile {tile} 的 AIV{v} 半块。按 tile READY 即消费；VF 最后读取及借用接收槽的 MTE3 完成后才发 FREE。'
                    '尾块屏蔽无效行列；空半区仍应答。',
                    [id, *consumer_deps], kinds={id:'UB tile READY'}, stage=f'S{consumer}', work=w,
                    tile=tile, aiv=v, directProducer=id,
                    signal=dict(kind='free', name=f'{id} AIV{v} RX_FREE'),
                    sync=dict(wait=f'{id} 的 UB READY，以及所需 GM 数据 READY',
                              publish='本 tile 输出 GM_READY；向 Cube 归还本 AIV 的 RX_FREE',
                              release='只释放本 AIV 接收槽；不释放 work bank 或持久快照'))
            reads += consumers
        return self.join(f'w{w}-S{consumer}', reads, [f'w{w} · S{consumer}', '所有 tile 完成'],
                         '等待全部输出 tile 和两 AIV 本地写入完成。此汇合不能作为各 tile 消费者的启动条件。', work=w)

    def build_jobs(self):
        phase = self.phase
        entry = self.join('phase-entry', [], [f'P{phase} 入口', '输入已就绪'],
            ('P0：kernel 输入就绪。' if phase==0 else f'PHASE 策略：P{phase-1} 全局阶段已完成且全部参与者越过 fence。')+
            '图中仅展开一个 cluster；其他 cluster 与入口前的阶段省略。')
        for w in range(4):
            bank, epoch = w%2, w//2
            chain = bank if phase in (1, 3) else None
            chunk = (epoch if phase == 1 else 1-epoch) if chain is not None else w
            deps, kinds = [entry], {entry:'阶段入口'}
            prev = self.works[w-2] if w >= 2 else None
            if prev:
                deps.append(prev['release']); kinds[prev['release']] = 'bank 复用 FREE'
                if chain is not None:
                    deps.append(prev['last']); kinds[prev['last']] = '同链状态 carry'
            first_si = PHASES[phase][0]
            first = self.vector(w, first_si, deps, kinds=kinds)
            if phase in (0, 2):
                last = self.cube(w, first_si+1, [first], duration=2 if phase == 0 else 3)
            elif self.arch == 'A3':
                prior = first
                for si in range(first_si+1, PHASES[phase][1]+1):
                    prior = (self.vector(w,si,[prior]) if self.stages[si]['unit']=='Vector' else self.cube(w,si,[prior]))
                last = prior
            elif phase == 1:
                # The decay branch is independent of RS; it must be ready before S6.
                base = self.vector(w,4,[first],suffix='-base',
                    formula='S4 独立分支：state_base=exp(G[c-1])[:,None]*S。这里只算 decay，不消费 RS。')
                residual = self.direct(w,3,4,2,[first],[],'RS')
                last = self.direct(w,5,6,4,[residual],[base],'state_update')
            else:
                dr = self.direct(w,10,11,2,[first],[],'interR')
                qstate = self.cube(w,10,[first],suffix='-Qstate', duration=4,
                    formula='S10 独立分支 Qstate=Qg.T@dO32；128×128 输出的四个 tile 汇总，结果写 GM。')
                last = self.direct(w,12,13,4,[dr],[qstate],'Ystate')
            self.jobs[last]['formula'] += (
                f'\n链 {chain} 的 chunk {chunk} 完成。'+('Snext 对下一 chunk 可见。' if chunk==0 else '本示例为末 chunk，无下一 chunk 消费时可不保留 final S。') if phase==1 else
                f'\n链 {chain} 的 chunk {chunk} 完成，dSprev 写独立 state_base；chunk=0 时写 dh0。dSnext 快照仍保留到 P4/S21。' if phase==3 else
                '\n本 work 的持久输出继续保留供后续阶段读取。')
            release = self.join(f'w{w}-bank-free', [last], [f'w{w} · bank{bank}', '临时区 FREE'],
                '本 work 的临时区最后读取/写入均已完成，可用于同 bank 下一 epoch。'
                '持久输出不由此 FREE 释放。'+('反向 carry 单独保护到下一 chunk 的 S9 复制完成，dSnext 快照保护到 S21。' if phase==3 else ''),
                work=w, signal=dict(kind='free',name=f'BANK_SCRATCH_FREE[{bank},epoch={epoch}]'))
            first_parts = [f'w{w}-S{first_si}-v{v}' for v in range(2)] if self.arch=='A5' else [first]
            self.works.append(dict(id=w,bank=bank,epoch=epoch,chain=chain,chunk=chunk,
                first=first,firstParts=first_parts,last=last,release=release,
                previousWork=prev['id'] if prev else None))
        drain = self.join('phase-drain', [w['release'] for w in self.works], [f'P{phase} drain','全部 work 完成'],
            '本 cluster 所有 work 完成；清空本地 pipe，确认所有已发 READY 对应的两个 AIV FREE 都已回收。drain 不释放后续阶段仍要读取的持久量。')
        self.join('phase-exit',[drain],[f'P{phase} 全局 fence','其他 cluster 省略'],
            '本图给出本 cluster 的到达条件。还必须等待所有其他驻留 cluster 到达；全局 fence 返回后才能进入下一 PHASE。'
            '这不是设备全核同步已经验证的声明。')

    def schedule(self):
        pending, done, free = dict(self.jobs), {}, {}
        previous_receivers, ticket = [[], []], 0
        order = {id:i for i,id in enumerate(pending)}
        while pending:
            candidates = []
            for id,j in pending.items():
                deps = j['deps'] + (previous_receivers[ticket%2] if 'directConsumers' in j else [])
                if any(d not in done for d in deps):
                    continue
                start = max([free.get(j['lane'],0), *[done[d]['end'] for d in deps]])
                candidates.append((start, order[id], id))
            if not candidates:
                raise ValueError('Unresolved dependency or slot deadlock: '+','.join(pending))
            start,_,id = min(candidates)
            j = pending.pop(id)
            if 'directConsumers' in j:
                slot, readers = ticket%2, list(previous_receivers[ticket%2])
                j['deps'] += readers
                j['depKinds'].update({d:'UB FREE · '+self.jobs[d]['lane'].upper() for d in readers})
                j['slot'],j['ticket'] = slot,ticket
                j['signal'] = dict(kind='ready',name=f'RX_READY[{slot}] ticket={ticket} → 两 AIV')
                j['sync'] = dict(wait=f'RX slot {slot}：两侧 FREE（'+(', '.join(readers) if readers else '启动 seed')+'）及操作数 READY',
                    publish=f'FIX 完成 → AIV0/AIV1 RX_READY[{slot}]，标签 w{j["work"]}/{j["stage"]}/tile{j["tile"]}/ticket{ticket}',
                    release='FIX 完成才可复用 L0C；UB 必须另等两个 AIV 最后 reader 完成')
                for cid in j['directConsumers']:
                    self.jobs[cid].update(slot=slot,ticket=ticket)
                previous_receivers[slot] = j['directConsumers']
                self.transfers.append(dict(producer=id, consumers=list(j['directConsumers']),
                    previousConsumers=readers, slot=slot, ticket=ticket, output=j['output']))
                ticket += 1
            duration = j.pop('duration')
            j['start'],j['end'] = round(start,6),round(start+duration,6)
            if j['lane']!='sync':
                free[j['lane']] = j['end']
            done[id] = j
        return sorted(done.values(),key=lambda e:(e['start'],order[e['id']]))

    def build(self):
        self.build_jobs()
        events = self.schedule()
        byid = {e['id']:e for e in events}
        end = byid['phase-exit']['end']+1
        def span(a,b,label,open=False):
            return dict(start=a,end=b,label=label,open=open)
        buffers=[]
        for bank in range(2):
            ranges=[]
            for w in self.works:
                if w['bank']==bank:
                    start=min(byid[id]['start'] for id in w['firstParts'])
                    ranges.append(span(start,byid[w['release']]['end'],f'w{w["id"]} / epoch {w["epoch"]}'))
            buffers.append(dict(id=f'bank{bank}',label=f'bank{bank} 临时区',ranges=ranges))
        if self.phase in (1,3):
            for chain in range(2):
                prior,nxt=self.works[chain],self.works[chain+2]
                writers=[e for e in events if e.get('work')==prior['id'] and e.get('stage')==f'S{PHASES[self.phase][1]}']
                buffers.append(dict(id=f'carry{chain}',label=f'链{chain} '+('Snext' if self.phase==1 else 'dSprev'),
                    ranges=[span(min(e['start'] for e in writers),byid[nxt['first']]['end'],f'chunk {prior["chunk"]} → {nxt["chunk"]}：写入至读完')] ))
        if self.phase==3:
            for w in self.works:
                buffers.append(dict(id=f'dSnext{w["id"]}',label=f'w{w["id"]} dSnext',
                    ranges=[span(min(byid[id]['start'] for id in w['firstParts']),end,'持久快照 → P4/S21',True)]))
        if self.arch=='A5' and self.transfers:
            for v in range(2):
                for slot in range(2):
                    ranges=[span(byid[t['producer']]['start'],byid[t['consumers'][v]]['end'],
                        f'w{byid[t["producer"]]["work"]} {t["output"]} #{t["ticket"]}') for t in self.transfers if t['slot']==slot]
                    buffers.append(dict(id=f'rx{v}-{slot}',label=f'AIV{v} UB[{slot}]',ranges=ranges))
        lanes = [dict(id='cube',label='Cube / FIX',kind='cube',detail='读入→计算→写完',exclusive=True)]
        lanes += ([dict(id=f'v{v}',label=f'AIV{v}',kind='vector',detail='拥有区 / 独立 UB',exclusive=True) for v in range(2)] if self.arch=='A5' else
                  [dict(id='vector',label='Vector',kind='vector',detail='两 AIV 操作汇总',exclusive=True)])
        lanes.append(dict(id='sync',label='汇合 / 同步',kind='other',detail='逻辑标记，非算力',exclusive=False))
        notes=('本图为 PHASE 策略内一个 cluster 的四个 work，两个 bank 各复用一次；完整输入在入口就绪。'
               'Cube 框汇总 operand 读取、MMAD、FIX；Vector 框汇总读取、计算、MTE3；同步条仅为逻辑条件，长度不是事件开销。'
               '只有依赖全部完成的任务才启动；可点击 FREE/carry 依赖回溯。')
        notes += (('P1 正向 0→1；' if self.phase==1 else 'P3 反向 1→0；')+'bank0/1 绑定两条独立 sequence/head 链，不允许同链状态乱序。'
                  if self.phase in (1,3) else '四个独立 chunk-head 任务，不能把 bank 复用误读为状态链。')
        if self.phase==3:
            notes += 'dSprev carry 与 dSnext 持久快照分开；S13 只结束本轮递推，不释放 S21 还要读取的 dSnext。SEQ 中还要等本 chunk S21 完成才能换代，因此不能直接照搬这里的 P3 bank 复用时刻。'
        notes += (('A5 本阶段直传边逐 64×64 tile 展开；两 AIV 各收 8 KiB、共享同一 ticket 顺序的两个槽。V→C 仍经 GM。'+('Qstate 经 GM。' if self.phase==3 else 'state_base 经 GM。')
                   if self.transfers else '本阶段两个 AIV 写 GM 准备操作数，Cube 输出写持久区，没有立即消费的 C→V 直传边。')
                  if self.arch=='A5' else 'A3 的 C/V 交接全部经 GM；GM_READY 之前完成写 pipe，FREE 之前确认最后 reader。')
        notes += '相同颜色代表执行单元，w0–w3 区分任务；没有估算重叠收益，也没有消除阶段 fence。'
        result=dict(id=f'{self.arch.lower()}-p{self.phase}', title=f'{self.arch} · P{self.phase} {PHASES[self.phase][2]} · 跨 work 流水',
            architecture=self.arch,strategy='PHASE',timeUnit='示意刻度',
            scope=f'P{self.phase} / S{PHASES[self.phase][0]}–S{PHASES[self.phase][1]}；4 work、2 bank；C=64，DK=DV=128。全部刻度为依赖示意。',
            notes=notes,end=end,initialStart=0,initialEvent=self.works[0]['firstParts'][0],initialZoom='auto',
            events=events,lanes=lanes,buffers=buffers,
            pipeline=dict(phase=f'P{self.phase}',works=self.works,directTransfers=self.transfers,
                          entry='phase-entry',drain='phase-drain',exit='phase-exit'))
        return result


def phase_scenes(stages):
    return [Pipeline(arch,phase,stages).build() for arch in ('A3','A5') for phase in range(4)]
