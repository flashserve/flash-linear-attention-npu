"""Rebuild the viewer's default plan from the reviewed A3/A5 design artifacts."""
from pathlib import Path
import hashlib
import json
import sys
from phase_scenes import phase_scenes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OP = ROOT / 'operators/chunk_gdn2_bwd'
SOURCES = {}


def read(relative):
    path = OP / relative
    SOURCES[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding='utf-8'))


STAGES = read('docs/evidence/stage-registry.json')
assert STAGES == read('a5/docs/evidence/stage-registry.json')
A3 = read('docs/evidence/resource-model.json')
A5 = read('a5/docs/evidence/resource-model.json')
CASES = read('cases/model-cases.json')
PERFORMANCE = read('docs/evidence/parametric-performance.json')
SOURCES['scripts/parametric_performance.py'] = hashlib.sha256((OP / 'scripts/parametric_performance.py').read_bytes()).hexdigest()


def lane(id, label, kind, detail='逻辑 Stage', exclusive=True):
    return dict(id=id, label=label, kind=kind, detail=detail, exclusive=exclusive)


def event(id, lane, start, end, label, formula, deps=(), signal=None, **extra):
    return dict(id=id, lane=lane, start=start, end=end, label=label, formula=formula,
                deps=list(deps), signal=signal, **extra)


def interval(start, end, label):
    return dict(start=start, end=end, label=label, open=False)


def scene(id, title, arch, strategy, events, lanes, buffers, notes, initial=None):
    end = max(e['end'] for e in events) + 1
    return dict(id=id, title=title, architecture=arch, strategy=strategy,
                scope='C=64，DK=DV=128；FP32 中间量。刻度仅表达依赖和占用，不是耗时或性能预测。',
                notes=notes, end=end, initialStart=0, initialEvent=initial or events[0]['id'],
                events=events, lanes=lanes, buffers=buffers)


def overview(arch, strategy):
    events, time, prior = [], 0, None
    boundaries = {2, 7, 9, 14, 22} if strategy == 'PHASE' else {2, 7, 22}
    for i, stage in enumerate(STAGES):
        if i in boundaries:
            eid = f'fence{i}'
            next_phase = {2: 'P1', 7: 'P2' if strategy == 'PHASE' else '反向链', 9: 'P3', 14: 'P4', 22: 'P5 / RAW'}[i]
            events.append(event(eid, 'sync', time, time + .5, ['全局完成', '→ ' + next_phase],
                '本图为全局阶段边界摘要；必须等待所有归属 work 完成，再进入下一阶段。' if i != 22 else '仅 RAW 模式：所有 partial 写入完成后归约。', [prior]))
            prior, time = eid, time + .5
        eid = stage['id']
        events.append(event(eid, stage['unit'].lower(), time, time + 1,
                            [eid, stage['name']], stage['formula'], [prior] if prior else [], stage=eid))
        prior, time = eid, time + 1
    byid = {e['id']: e for e in events}
    buffers = [dict(id='carry', label='dSnext 快照', ranges=[interval(byid['S9']['start'], byid['S21']['end'], 'S9 → S21 tail 完成后释放')])]
    notes = ('逻辑阅读顺序图：串接线表示安全先后顺序，不要求无关 GEMM 串行执行；此图不是单核物理排程。'
             'P1 按序列正向递推，P3 按序列反向递推；同一链不能当成独立 chunk 并发。'
             'PHASE：P0→P1→P2→P3→P4；SEQ：P0→P1→归属反向链 S7–S21。'
             'S22 仅 RAW 模式。dSnext 不能在 S13 提前释放。')
    if arch == 'A5':
        notes += ' A5 的 C→V Stage 框为汇总；实际按 tile READY 即消费，不能等整个 Stage 完成，见“双槽直传”场景。'
    return scene(f'{arch.lower()}-{strategy.lower()}', f'{arch} · {strategy} · 完整反向', arch, strategy,
                 events, [lane('vector', 'Vector', 'vector'), lane('cube', 'Cube', 'cube'), lane('sync', '全局边界', 'other')], buffers, notes)


def wy(arch):
    # Two INDEPENDENT sequence/head work items, not adjacent states of one chain.
    # Greedy scheduling exposes cross-work C/V overlap without claiming device timing.
    events, available, ends = [], {'cube': 0, 'vector': 0}, {}
    pending = [(work, stage) for stage in range(14, 22) for work in range(2)]
    while pending:
        candidates = []
        for work, si in pending:
            prev = f'w{work}-S{si-1}'
            if si > 14 and prev not in ends:
                continue
            unit = STAGES[si]['unit'].lower()
            candidates.append((max(available[unit], ends.get(prev, 0)), si, work, unit))
        start, si, work, unit = min(candidates)
        stage, eid = STAGES[si], f'w{work}-S{si}'
        duration = 2 if unit == 'cube' else 1
        deps = [f'w{work}-S{si-1}'] if si > 14 else []
        signal = dict(kind='free', name=f'BANK_FREE[{work}]') if si == 21 else None
        formula = f'work {work} / GM bank {work}：\n' + stage['formula']
        if arch == 'A5' and si in (15, 17):
            formula += '\n直传支路按 tile 生产/消费；此框仅汇总该 Stage。其余输出写 GM。'
        events.append(event(eid, unit, start, start+duration, [eid, stage['name']], formula, deps, signal, stage=stage['id'], work=work))
        ends[eid] = available[unit] = start + duration
        pending.remove((work, si))
    buffers = [dict(id=f'bank{w}', label=f'GM bank {w}', ranges=[interval(0, ends[f'w{w}-S21'], f'work {w} · 含 dSnext')]) for w in range(2)]
    return scene(f'{arch.lower()}-wy', f'{arch} · WY 跨 work 流水', arch, 'SEQ', events,
        [lane('vector', 'Vector', 'vector'), lane('cube', 'Cube', 'cube')], buffers,
        '两条独立 sequence/head 的反向 work，分别占 bank 0 / 1；单个 work 内依赖与跨 work 调度分开。'
        '入口假设：P0/P1 以及该 work 的 S7–S13 已完成，所需持久量与 dSnext 快照均已就绪。'
        '示意框合并 Stage 内多组 GEMM、搬运和本地 pipe 等待，不能用于估计实际重叠率。'
        + ('A5 只直传 dY_positive 和 dAerase；负号处理后的 dY 写 GM，X/D 也保留 GM。' if arch == 'A5' else 'A3 的 C/V 交接全部经 GM；bank 960 KiB，slot 回绕前等待 FREE。'), 'w0-S19')


def direct():
    events, buffers, ends = [], [], {}
    cfree, vfree = 0, [0, 0]
    ranges = {(v, slot): [] for v in range(2) for slot in range(2)}
    for tile in range(4):
        slot = tile % 2
        deps = ([f'c{tile-1}'] if tile else []) + ([f'v0-{tile-2}', f'v1-{tile-2}'] if tile >= 2 else [])
        start = max([cfree, *[ends[d] for d in deps]])
        eid = f'c{tile}'
        end = start + 1
        events.append(event(eid, 'cube', start, end, [f'S5 tile {tile}', f'UB slot {slot}'],
            f'S5 state_update 的第 {tile} 个 64×64 FP32 tile；Fixpipe 按 M 分成两个 32×64 半块，各 8 KiB。'
            f'等待两侧 FREE[{slot}] 后写入，各自发布 READY[{slot}]。L0C 直到 Fixpipe 完成才可复用。', deps,
            dict(kind='ready', name=f'READY[{slot}] → 两个 AIV'), stage='S5', tile=tile, slot=slot))
        ends[eid] = cfree = end
        for v in range(2):
            vid = f'v{v}-{tile}'
            vs = max(end, vfree[v]); ve = vs + (2 if v == 0 else 2.25)
            events.append(event(vid, f'v{v}', vs, ve, [f'S6 AIV{v}', f'tile {tile} / slot {slot}'],
                f'AIV{v} 等待 READY[{slot}]，读取 8 KiB 半块，累加 state_base 并写回；完成读/写保护后发布 FREE[{slot}]。'
                '尾块先清零无效元素，空半块仍须应答。', [eid], dict(kind='free', name=f'AIV{v} FREE[{slot}]'), stage='S6', tile=tile, slot=slot))
            ends[vid] = vfree[v] = ve
            ranges[v, slot].append(interval(start, ve, f'tile {tile}：写入→读完'))
    for (v, slot), occupied in ranges.items():
        buffers.append(dict(id=f'ub{v}-{slot}', label=f'AIV{v} UB[{slot}]', ranges=occupied))
    return scene('a5-direct', 'A5 · S5→S6 双槽直传', 'A5', 'PHASE', events,
        [lane('cube', 'Cube / Fix', 'cube', '64×64 FP32'), lane('v0', 'AIV0', 'vector', '32×64 / 8 KiB'), lane('v1', 'AIV1', 'vector', '32×64 / 8 KiB')], buffers,
        '128×128 state_update 共 4 个物理 tile。每个 AIV 有 2×8 KiB 接收槽；第 2/3 块必须等两个 AIV 归还第 0/1 块的槽。'
        'S6 必须逐 tile 消费，不能等 S5 全部生产完，避免双槽死锁。退出前 drain 两侧 FREE。'
        '图中故意设置两个消费者不同示意时长以检查双侧应答，非硬件周期。mode4 事件及 VF wait 仍需设备 microprobe。')


def main():
    scenes = [overview(a, s) for a in ('A3', 'A5') for s in ('PHASE', 'SEQ')] + phase_scenes(STAGES) + [wy(a) for a in ('A3', 'A5')] + [direct()]
    plan = dict(schemaVersion=1, id='gdn2-backward-a3-a5', title='GDN2 反向大融合 · A3 / A5',
        description='完整 S0–S22、A3/A5 的 P0–P4 跨 work 流水、状态链与双槽同步，以及参数化性能模型。',
        timeUnit='示意刻度', scenes=scenes,
        design=dict(revision='A3+A5 detailed design · P0–P3 visualization / 2026-11-01', stages=STAGES,
                    resources={'A3': A3, 'A5': A5}, cases=CASES, sourceHashes=SOURCES,
                    performance=PERFORMANCE, validation='CPU 数学验证 23 例通过；NPU 时序、编译资源与性能待实测。'))
    (HERE/'plans/gdn2-design.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    # Independent Python oracle fixtures for the viewer's interactive JS estimator.
    sys.path.insert(0, str(OP/'scripts'))
    from parametric_performance import evaluate
    profile = dict(cube_fp32_flops_per_s=1e13, vector_pair_exp_elements_per_s=1e11,
        gm_interface_bytes_per_s=5e11, scan_forward_us_per_chunk=2, scan_backward_us_per_chunk=3,
        cv_l0c_to_ub_bytes_per_s=1e12, launch_us=4, barrier_us=2,
        h200_us={str(c['id']):1000 for c in CASES}, rate_basis='measured_effective', source='synthetic test fixture only')
    fixtures = [dict(case=c['id'], arch=a, strategy=s, clusters=p, raw=raw, profile=profile,
                    expected=evaluate(c,a,profile,s,p,raw))
                for c in (CASES[2], CASES[20], CASES[26]) for a in ('atlas_a2_a3','ascend950')
                for s in ('PHASE','SEQ') for p, raw in ((1,False),(4,True))]
    (HERE/'tests/performance-fixtures.json').write_text(json.dumps(fixtures, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    print(f'{len(scenes)} scenes, {sum(len(s["events"]) for s in scenes)} events, {len(fixtures)} Python model fixtures')


if __name__ == '__main__':
    main()
