(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const fields = [
    ['cube_fp32_flops_per_s','FP32 Cube · TFLOP/s',1e12],
    ['vector_pair_exp_elements_per_s','成对 exp · G elements/s',1e9],
    ['gm_interface_bytes_per_s','GM 接口请求 · GB/s',1e9],
    ['scan_forward_us_per_chunk','正向链 · µs/chunk',1],
    ['scan_backward_us_per_chunk','反向链 · µs/chunk',1],
    ['cv_l0c_to_ub_bytes_per_s','L0C→UB · GB/s',1e9],
    ['launch_us','启动开销 · µs（可选）',1],
    ['barrier_us','单次 fence · µs（可选）',1]
  ];
  const fmt = x => x.toLocaleString('zh-CN', {maximumFractionDigits:3});
  const bytes = x => x>=2**30 ? fmt(x/2**30)+' GiB' : fmt(x/1024)+' KiB';
  function node(tag, text, cls) { const e=document.createElement(tag); if (text!=null) e.textContent=text; if(cls)e.className=cls;return e; }
  function table(target, heads, rows) {
    target.replaceChildren(); const t=node('table'), head=node('thead'), tr=node('tr');
    heads.forEach(h=>tr.append(node('th',h)));head.append(tr);t.append(head);
    const body=node('tbody'); rows.forEach(row=>{const r=node('tr');row.forEach(c=>r.append(node('td',c)));body.append(r);});t.append(body);target.append(t);
  }
  function metric(target, label, value, note='') {const d=node('div',null,'metric');d.append(node('span',label),node('strong',value),node('small',note));target.append(d);}
  function render(plan, scene, changed, selectStage) {
    const d=plan.design;
    $('design-panel').hidden = !d; $('model-panel').hidden = !d;
    if (!d) return;
    const arch=scene.architecture || 'A3', r=d.resources[arch], isA5=arch==='A5';
    const capacities=r.capacity_KiB || r.per_unit_capacity_KiB, live=r.live_or_reserved_KiB || r.per_unit_reserved_or_live_KiB;
    $('design-caption').textContent=arch+' · '+scene.strategy+' / '+d.revision;
    $('design-validation').textContent=d.validation;
    $('resource-metrics').replaceChildren();
    metric($('resource-metrics'),'单个 GM bank',bytes(r.bank_bytes),'每个 cluster 两个 bank');
    metric($('resource-metrics'),'UB 预留 / 容量',`${live.UB} / ${capacities.UB} KiB`,isA5?'200 KiB 数据 + 32 KiB spill 预算':'每个 AIV；尚余 8 KiB');
    metric($('resource-metrics'),'L0C 使用 / 容量',`${live.L0C} / ${capacities.L0C} KiB`,isA5?'2 × 16 KiB；原生 FP32':'1 × 16 KiB；原生 FP32');
    metric($('resource-metrics'),'C→V 交接',isA5?'6 条直传边':'全部经 GM',isA5?'每 chunk 减少 480 KiB GM 请求':'HF32 关闭；保护各级 buffer');
    table($('capacity-table'),['存储','预留或活跃 / KiB','容量 / KiB'],Object.keys(capacities).map(k=>[k,live[k],capacities[k]]));
    table($('bank-table'),['GM bank 区域','偏移 [起, 末) / KiB','大小 / KiB'],Object.entries(r.bank_regions_KiB).map(([name,[a,b]])=>[name,`${a}–${b}`,b-a]));
    $('direct-details').hidden=!isA5;
    if(isA5) {
      table($('direct-table'),['生产 → 消费','张量','载荷 / chunk'],r.direct_edges.map(e=>[`${e.producer} → ${e.consumer}`,e.producer==='S15'?'dY_positive':e.name,bytes(e.payload_bytes)]));
      table($('ub-table'),['AIV UB 区域','偏移 [起, 末) / KiB'],Object.entries(r.ub_regions_KiB).map(([n,[a,b]])=>[n,`${a}–${b}`]));
    }
    $('stage-catalog').replaceChildren();
    for(const s of d.stages) {
      const button=node('button',s.id,'stage-chip '+s.unit.toLowerCase());button.type='button';button.title=s.name+'\n'+s.formula;
      const match=scene.events.find(e=>e.stage===s.id);button.disabled=!match;
      button.onclick=()=>selectStage(match.id);$('stage-catalog').append(button);
    }
    const settings=d.settings ||= {caseId:3, clusters:1, raw:false, profiles:{}};
    settings.profiles ||= {}; const profile=settings.profiles[arch] ||= {};
    $('model-caption').textContent=arch+' · '+scene.strategy+' · 参数化估算';
    const caseSelect=$('model-case');caseSelect.replaceChildren();
    for(const c of d.cases) {const o=node('option',`#${c.id} · B${c.batch} H${c.heads} · ${fmt(c.chunk_head_tasks)} chunk-head`);o.value=c.id;caseSelect.append(o);}
    if(!d.cases.some(c=>c.id===settings.caseId)) settings.caseId=d.cases[0].id;
    caseSelect.value=settings.caseId;
    $('model-clusters').value=settings.clusters;$('model-raw').checked=settings.raw;
    $('rate-fields').replaceChildren();
    for (const [key,label,scale] of fields) {
      if(key==='cv_l0c_to_ub_bytes_per_s'&&!isA5)continue;
      const l=node('label',label), input=node('input');input.type='number';input.step='any';input.min='0';input.placeholder='待输入';input.id='rate-'+key;
      input.value=profile[key]==null?'':profile[key]/scale;
      input.oninput=()=>{profile[key]=input.value===''?null:Number(input.value)*scale;update();};l.append(input);$('rate-fields').append(l);
    }
    function baselineInput() {$('model-h200').value=(profile.h200_us || {})[String(settings.caseId)] ?? '';}
    baselineInput();
    $('model-source').value=profile.source || '';
    $('model-source').oninput=()=>{profile.source=$('model-source').value;update();};
    caseSelect.onchange=()=>{settings.caseId=Number(caseSelect.value);baselineInput();update();};
    $('model-clusters').oninput=()=>{settings.clusters=Number($('model-clusters').value);update();};
    $('model-raw').onchange=()=>{settings.raw=$('model-raw').checked;update();};
    $('model-h200').oninput=()=>{profile.h200_us ||= {};profile.h200_us[String(settings.caseId)]=$('model-h200').value===''?null:Number($('model-h200').value);update();};
    $('clear-rates').onclick=()=>{settings.profiles[arch]={};render(plan,scene,changed,selectStage);changed();};
    function update(save=true) {
      const c=d.cases.find(c=>c.id===settings.caseId);
      $('case-notes').textContent=`序列长度 [${c.sequence_lengths.join(', ')}]；C=64，DK=DV=128。`+
        (c.interpretation ? '解释：'+c.interpretation+'。' : '')+(c.issues.length?'原表差异：'+c.issues.join('；'):'');
      $('model-result').replaceChildren();$('constraint-table').replaceChildren();$('model-error').textContent='';
      try {
        const result=window.DesignModel.evaluate(c,arch,profile,scene.strategy,settings.clusters,settings.raw,r);
        metric($('model-result'),'持久 workspace',bytes(result.persistent_workspace_bytes),scene.strategy+' 策略');
        metric($('model-result'),'用户 workspace',bytes(result.user_workspace_bytes),'持久 + 双 bank + 同步 + RAW partial');
        metric($('model-result'),'API + 用户 workspace',bytes(result.api_and_user_workspace_bytes),'不含框架驻留、系统 workspace 与碎片');
        metric($('model-result'),'模型时间',result.model_time_floor_us==null?'待补参数':fmt(result.model_time_floor_us)+' µs',result.model_time_floor_us==null?`还缺 ${result.missing_parameters.length} 项`:'约束项最大值 + 启动与 fence');
        metric($('model-result'),'H200 目标时间',result.target_us==null?'待逐例基线':fmt(result.target_us)+' µs',arch==='A3'?'≤ 2 × H200 时间（0.5 × 吞吐）':'≤ 1 × H200 时间（1.0 × 吞吐）');
        metric($('model-result'),'判定',result.verdict==='PARAMETERS_PENDING'?'参数待补':result.verdict==='H200_BASELINE_PENDING'?'基线待补':result.verdict==='BELOW_MODEL_ESTIMATE'?'目标低于模型估算':'模型未排除目标','均不代表性能验收通过');
        const rows=[['Cube padded FLOPs',fmt(c.gemm_flops_padded)],['Pair exp 元素',fmt(c.pair_exp_elements)],['GM 必需接口请求',bytes(result.gm_compulsory_request_bytes)],['C→V 直传载荷',bytes(result.cv_direct_payload_bytes)],['减少的瞬时 GM 请求',bytes(result.avoided_transient_gm_requests_vs_gm_path_bytes)]];
        if(result.resource_constraints_us) for(const [key,value] of Object.entries(result.resource_constraints_us)) rows.push([key,fmt(value)+' µs']);
        table($('constraint-table'),['工作量 / 模型约束','值'],rows);
      } catch(error) { $('model-error').textContent=error.message; }
      if(save) changed();
    }
    update(false);
  }
  window.DesignPanel={render};
})();
