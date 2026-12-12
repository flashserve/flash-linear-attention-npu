(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PipelineModel = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  const nonempty = value => typeof value === 'string' && value.trim().length > 0;
  const finite = value => typeof value === 'number' && Number.isFinite(value);

  function validatePlan(plan) {
    const errors = [];
    const check = (ok, message) => { if (!ok) errors.push(message); return ok; };
    if (!check(object(plan), '方案必须是 JSON 对象。')) return errors;
    check(plan.schemaVersion === 1, 'schemaVersion 必须为 1。');
    for (const key of ['id', 'title', 'timeUnit']) check(nonempty(plan[key]), `${key} 必须是非空字符串。`);
    check(typeof plan.description === 'string', 'description 必须是字符串。');
    if (!check(Array.isArray(plan.scenes) && plan.scenes.length > 0, 'scenes 必须包含至少一个场景。')) return errors;
    const sceneIds = new Set();
    for (const [si, scene] of plan.scenes.entries()) {
      const prefix = `场景 ${si + 1}`;
      if (!check(object(scene), `${prefix} 必须是对象。`)) continue;
      check(nonempty(scene.id) && !sceneIds.has(scene.id), `${prefix} 的 id 必须非空且唯一。`);
      sceneIds.add(scene.id);
      for (const key of ['title', 'scope', 'notes']) check(typeof scene[key] === 'string', `${prefix}.${key} 必须是字符串。`);
      check(finite(scene.end) && scene.end > 0, `${prefix}.end 必须是大于 0 的有限数值。`);
      check(finite(scene.initialStart) && scene.initialStart >= 0 && scene.initialStart < scene.end, `${prefix}.initialStart 必须在时间范围内。`);
      if (!check(Array.isArray(scene.lanes) && scene.lanes.length > 0, `${prefix}.lanes 不能为空。`)) continue;
      const lanes = new Map();
      for (const lane of scene.lanes) {
        if (!check(object(lane), `${prefix} 泳道必须是对象。`)) continue;
        check(nonempty(lane.id) && !lanes.has(lane.id), `${prefix} 泳道 id 必须非空且唯一。`);
        check(nonempty(lane.label) && typeof lane.detail === 'string', `${prefix} 泳道 label/detail 无效。`);
        check(['cube', 'vector', 'dma', 'other'].includes(lane.kind), `${prefix} 泳道 ${lane.id} 的 kind 无效。`);
        check(typeof lane.exclusive === 'boolean', `${prefix} 泳道 ${lane.id} 必须指定 exclusive。`);
        lanes.set(lane.id, lane);
      }
      if (!check(Array.isArray(scene.events) && scene.events.length > 0, `${prefix}.events 不能为空。`)) continue;
      const events = new Map();
      for (const event of scene.events) {
        if (!check(object(event), `${prefix} 任务必须是对象。`)) continue;
        const name = `${prefix} / ${event.id}`;
        check(nonempty(event.id) && !events.has(event.id), `${name}：任务 id 必须非空且唯一。`);
        check(lanes.has(event.lane), `${name}：泳道 ${event.lane} 不存在。`);
        check(finite(event.start) && finite(event.end) && event.start >= 0 && event.end > event.start && event.end <= scene.end, `${name}：需满足 0 ≤ start < end ≤ 场景 end。`);
        check(Array.isArray(event.label) && event.label.length >= 1 && event.label.length <= 2 && event.label.every(nonempty), `${name}：label 必须包含 1—2 行非空文字。`);
        check(nonempty(event.formula), `${name}：formula 不能为空。`);
        check(Array.isArray(event.deps) && event.deps.every(nonempty) && new Set(event.deps).size === event.deps.length, `${name}：deps 必须是没有重复项的任务 id 数组。`);
        check(event.signal === null || (object(event.signal) && ['ready', 'free'].includes(event.signal.kind) && nonempty(event.signal.name)), `${name}：signal 必须为 null 或 {kind: ready/free, name: 信号名}。`);
        if (event.depKinds !== undefined) check(object(event.depKinds) && Object.entries(event.depKinds).every(([id,kind])=>Array.isArray(event.deps)&&event.deps.includes(id)&&nonempty(kind)), `${name}：依赖类型必须对应已有 deps。`);
        if (event.sync !== undefined) check(object(event.sync) && Object.values(event.sync).every(v=>typeof v==='string'), `${name}：同步说明必须是文字对象。`);
        events.set(event.id, event);
      }
      check(events.has(scene.initialEvent), `${prefix}.initialEvent 指向不存在的任务。`);
      if (scene.pipeline !== undefined) validatePipeline(scene, events, check, prefix);
      for (const event of events.values()) {
        if (!Array.isArray(event.deps)) continue;
        for (const dependency of event.deps) {
          const producer = events.get(dependency);
          if (!check(!!producer, `${prefix} / ${event.id}：依赖 ${dependency} 不存在。`)) continue;
          check(dependency !== event.id, `${prefix} / ${event.id}：不能依赖自己。`);
          check(producer.end <= event.start, `${prefix} / ${event.id}：${dependency} 在 ${producer.end} 才完成，本任务却在 ${event.start} 开始。`);
        }
      }
      // Kahn's algorithm avoids recursion limits on long dependency chains.
      const indegree = new Map([...events].map(([id]) => [id, 0]));
      const children = new Map([...events].map(([id]) => [id, []]));
      for (const event of events.values()) for (const dep of Array.isArray(event.deps) ? event.deps : []) {
        if (events.has(dep)) { indegree.set(event.id, indegree.get(event.id) + 1); children.get(dep).push(event.id); }
      }
      const queue = [...indegree].filter(([, degree]) => degree === 0).map(([id]) => id);
      let visited = 0;
      for (let qi = 0; qi < queue.length; qi++) {
        visited++;
        for (const child of children.get(queue[qi])) { indegree.set(child, indegree.get(child) - 1); if (!indegree.get(child)) queue.push(child); }
      }
      check(visited === events.size, `${prefix}：依赖关系中存在环。`);
      for (const lane of lanes.values()) {
        if (!lane.exclusive) continue;
        const items = [...events.values()].filter(e => e.lane === lane.id).sort((a, b) => a.start - b.start);
        let previous = null;
        for (const item of items) {
          if (previous) check(item.start >= previous.end, `${prefix} / ${lane.label}：任务 ${previous.id} 与 ${item.id} 时间重叠。`);
          if (!previous || item.end > previous.end) previous = item;
        }
      }
      if (!check(Array.isArray(scene.buffers), `${prefix}.buffers 必须是数组（可以为空）。`)) continue;
      const bufferIds = new Set();
      for (const buffer of scene.buffers) {
        if (!check(object(buffer), `${prefix} 缓冲必须是对象。`)) continue;
        check(nonempty(buffer.id) && !bufferIds.has(buffer.id), `${prefix} 缓冲 id 必须非空且唯一。`);
        bufferIds.add(buffer.id);
        check(nonempty(buffer.label), `${prefix} 缓冲 label 不能为空。`);
        if (!check(Array.isArray(buffer.ranges), `${prefix} / ${buffer.id} 的 ranges 必须是数组。`)) continue;
        const ranges = [];
        for (const range of buffer.ranges) {
          if (!check(object(range), `${prefix} / ${buffer.id} 的占用区间必须是对象。`)) continue;
          check(finite(range.start) && finite(range.end) && range.start >= 0 && range.end > range.start && range.end <= scene.end, `${prefix} / ${buffer.id}：缓冲占用时间无效。`);
          check(nonempty(range.label) && typeof range.open === 'boolean', `${prefix} / ${buffer.id}：占用区间 label/open 无效。`);
          check(!range.open || range.end === scene.end, `${prefix} / ${buffer.id}：未释放的区间应持续到场景 end。`);
          ranges.push(range);
        }
        ranges.sort((a, b) => a.start - b.start);
        let previous = null;
        for (const range of ranges) {
          if (previous) check(range.start >= previous.end, `${prefix} / ${buffer.label}：${previous.label} 与 ${range.label} 占用冲突。`);
          if (!previous || range.end > previous.end) previous = range;
        }
      }
    }
    if (plan.design !== undefined) validateDesign(plan, check);
    return errors;
  }

  function validatePipeline(scene, events, check, prefix) {
    const p=scene.pipeline;
    if(!check(object(p)&&Array.isArray(p.works)&&Array.isArray(p.directTransfers), `${prefix}：pipeline 结构无效。`))return;
    const edge=(consumer,producer,label)=>{
      const e=events.get(consumer);
      check(!!e&&events.has(producer)&&Array.isArray(e.deps)&&e.deps.includes(producer), `${prefix}：缺少 ${label} 依赖 ${producer} → ${consumer}。`);
    };
    for(const key of ['entry','drain','exit'])check(nonempty(p[key])&&events.has(p[key]), `${prefix}：pipeline.${key} 无效。`);
    const works=new Map();
    for(const w of p.works){
      if(!check(object(w)&&Number.isInteger(w.id)&&Array.isArray(w.firstParts)&&w.firstParts.length>0,`${prefix}：work 结构无效。`))continue;
      check(!works.has(w.id),`${prefix}：work id 重复。`);works.set(w.id,w);
      for(const id of [...w.firstParts,w.first,w.last,w.release])check(events.has(id),`${prefix}：work 任务 ${id} 不存在。`);
      for(const id of w.firstParts)edge(id,p.entry,'阶段入口');
      edge(w.release,w.last,'work 完成');edge(p.drain,w.release,'退出 drain');
    }
    edge(p.exit,p.drain,'全局阶段边界');
    for(const w of works.values())if(w.previousWork!=null){
      const prev=works.get(w.previousWork);
      if(!check(!!prev,`${prefix}：上一 work 不存在。`))continue;
      check(w.bank===prev.bank,`${prefix}：复用 work 必须属于同 bank。`);
      for(const id of w.firstParts){edge(id,prev.release,'bank FREE');if(w.chain!=null)edge(id,prev.last,'状态 carry');}
      if(w.chain!=null)check(w.chain===prev.chain&&w.chunk===prev.chunk+(p.phase==='P1'?1:-1),`${prefix}：状态链方向不符。`);
    }
    const slots=[[],[]];
    for(const [ticket,t] of p.directTransfers.entries()){
      if(!check(object(t)&&Array.isArray(t.consumers)&&t.consumers.length===2&&Array.isArray(t.previousConsumers),`${prefix}：direct transfer 无效。`))continue;
      check(t.ticket===ticket&&t.slot===ticket%2,`${prefix}：直传 ticket/slot 回绕无效。`);
      for(const cid of t.consumers)edge(cid,t.producer,'UB READY');
      const expected=slots[ticket%2];
      check(JSON.stringify(t.previousConsumers)===JSON.stringify(expected),`${prefix}：必须等待上一代两个 AIV 归还槽。`);
      for(const cid of expected)edge(t.producer,cid,'双侧 UB FREE');
      slots[ticket%2]=t.consumers;
    }
  }

  function validateDesign(plan, check) {
    const d = plan.design;
    if (!check(object(d), 'design 必须是对象。')) return;
    check(typeof d.revision === 'string' && typeof d.validation === 'string', 'design 版本/验证说明无效。');
    check(Array.isArray(d.stages) && d.stages.length > 0 && d.stages.every(s=>object(s) && nonempty(s.id) && ['Cube','Vector'].includes(s.unit) && nonempty(s.name) && nonempty(s.formula)), 'design.stages 阶段目录无效。');
    const regions = value => object(value) && Object.values(value).every(v=>Array.isArray(v) && v.length===2 && v.every(finite) && v[0]>=0 && v[1]>v[0]);
    const numbers = value => object(value) && Object.keys(value).length>0 && Object.values(value).every(v=>finite(v)&&v>=0);
    if (check(object(d.resources), 'design.resources 无效。')) for(const arch of ['A3','A5']) {
      const r=d.resources[arch];
      if(!check(object(r), '缺少 '+arch+' 资源。')) continue;
      check(finite(r.bank_bytes)&&r.bank_bytes>0&&regions(r.bank_regions_KiB), arch+' GM 分区无效。');
      const cap=r.capacity_KiB || r.per_unit_capacity_KiB, live=r.live_or_reserved_KiB || r.per_unit_reserved_or_live_KiB;
      check(numbers(cap)&&numbers(live)&&['UB','L0C'].every(k=>finite(cap[k])&&finite(live[k]))&&Object.keys(cap||{}).every(k=>finite(live?.[k])), arch+' 片上容量无效。');
      if(arch==='A5') {
        check(regions(r.ub_regions_KiB), 'A5 UB 分区无效。');
        check(finite(r.cv_payload_per_chunk_bytes)&&r.cv_payload_per_chunk_bytes>=0, 'A5 直传载荷无效。');
        check(Array.isArray(r.direct_edges)&&r.direct_edges.every(e=>object(e)&&['producer','consumer','name'].every(k=>nonempty(e[k]))&&finite(e.payload_bytes)&&e.payload_bytes>=0), 'A5 直传边无效。');
      }
    }
    const keys=['id','batch','heads','chunk_head_tasks','seq_persistent_bytes','phase_persistent_bytes','api_residency_bytes','gemm_flops_padded','pair_exp_elements'];
    const validCase=c=>object(c)&&keys.every(k=>Number.isSafeInteger(c[k])&&c[k]>=0)&&['chunks_per_sequence','sequence_lengths'].every(k=>Array.isArray(c[k])&&c[k].every(n=>Number.isSafeInteger(n)&&n>=0))&&Array.isArray(c.issues)&&c.issues.every(x=>typeof x==='string')&&(c.interpretation==null||typeof c.interpretation==='string');
    check(Array.isArray(d.cases)&&d.cases.length>0&&d.cases.every(validCase), 'design.cases 用例或工作量无效。');
    for(const scene of plan.scenes) if(object(scene)) check(['A3','A5'].includes(scene.architecture)&&['PHASE','SEQ'].includes(scene.strategy), '含 design 的场景必须指定 A3/A5 和 PHASE/SEQ。');
    if(d.settings!==undefined) {
      const s=d.settings;
      if(!check(object(s), 'design.settings 无效。')) return;
      check((finite(s.caseId)||s.caseId==null)&&(finite(s.clusters)||s.clusters==null)&&typeof s.raw==='boolean', '模型选择参数无效。');
      if(check(object(s.profiles), '模型 profiles 必须是对象。')) for(const p of Object.values(s.profiles)) {
        if(!check(object(p), '架构参数必须是对象。')) continue;
        for(const [k,v] of Object.entries(p)) {
          if(k==='source'||k==='rate_basis') check(typeof v==='string', '参数来源必须是文字。');
          else if(k==='h200_us') check(object(v)&&Object.values(v).every(n=>n==null||finite(n)), 'H200 基线无效。');
          else check(v==null||finite(v), '速率参数必须是数值或 null。');
        }
      }
    }
  }

  function ancestors(scene, eventId) {
    const map = new Map(scene.events.map(event => [event.id, event]));
    const result = new Set(), pending = [eventId];
    while (pending.length) {
      const id = pending.pop();
      if (result.has(id) || !map.has(id)) continue;
      result.add(id); pending.push(...map.get(id).deps);
    }
    return result;
  }
  return {validatePlan, ancestors};
});
