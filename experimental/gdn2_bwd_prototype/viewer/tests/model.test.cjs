const assert=require('node:assert/strict');
const {validatePlan,ancestors}=require('../src/model.js');
const {evaluate}=require('../src/performance.js');
const original=require('../plans/gdn2-design.json'),fixtures=require('./performance-fixtures.json');
const copy=()=>JSON.parse(JSON.stringify(original)),checks=[];
function test(name,fn){fn();checks.push(name);}
function near(a,b,label){assert.equal(typeof a,typeof b,label);if(typeof b==='number')assert(Math.abs(a-b)<=1e-10*Math.max(1,Math.abs(b)),`${label}: ${a} vs ${b}`);else assert.deepEqual(a,b,label);}
function oracle(result,expected){for(const [k,v] of Object.entries(result)){if(v&&typeof v==='object'&&!Array.isArray(v))for(const [x,y] of Object.entries(v))near(y,expected[k][x],k+'.'+x);else near(v,expected[k],k);}}
test('15 scenes / 496 tasks cover 23 stages on both architectures',()=>{
 assert.deepEqual(validatePlan(original),[]);assert.equal(original.scenes.length,15);assert.equal(original.scenes.reduce((n,s)=>n+s.events.length,0),496);
 for(const s of original.scenes.slice(0,4)){
  assert.deepEqual(s.events.filter(e=>e.stage).map(e=>e.stage),original.design.stages.map(s=>s.id));
  assert.equal(s.buffers[0].ranges[0].end,s.events.find(e=>e.id==='S21').end);
 }
 assert(ancestors(original.scenes[0],'S21').has('S9'));
});
test('All eight P0-P3 pipelines overlap independent C/V work and reuse both banks',()=>{
 const scenes=original.scenes.filter(s=>s.pipeline);assert.equal(scenes.length,8);
 for(const arch of ['A3','A5'])for(let p=0;p<4;p++)assert(scenes.some(s=>s.id===`${arch.toLowerCase()}-p${p}`));
 for(const s of scenes){
  const map=new Map(s.events.map(e=>[e.id,e]));assert.equal(s.pipeline.works.length,4);
  const cube=s.events.filter(e=>e.lane==='cube'),vector=s.events.filter(e=>['vector','v0','v1'].includes(e.lane));
  assert(cube.some(c=>vector.some(v=>c.work!==v.work&&c.start<v.end&&v.start<c.end)),s.id+' must show cross-work overlap');
  for(const w of s.pipeline.works){
   assert(map.get(w.release).deps.includes(w.last));assert(map.get(s.pipeline.drain).deps.includes(w.release));
   const range=s.buffers.find(b=>b.id===`bank${w.bank}`).ranges[w.epoch];
   assert.equal(range.start,Math.min(...w.firstParts.map(id=>map.get(id).start)));assert.equal(range.end,map.get(w.release).end);
   if(w.previousWork!=null)for(const first of w.firstParts)assert(map.get(first).deps.includes(s.pipeline.works[w.previousWork].release));
  }
  assert(map.get(s.pipeline.exit).deps.includes(s.pipeline.drain));
 }
});
test('Forward/reverse carry and P3 snapshots have distinct lifetimes',()=>{
 for(const s of original.scenes.filter(s=>s.pipeline&&['P1','P3'].includes(s.pipeline.phase))){
  const map=new Map(s.events.map(e=>[e.id,e])),p=s.pipeline;
  for(const w of p.works.filter(w=>w.previousWork!=null)){
   const prev=p.works[w.previousWork];assert.equal(prev.chain,w.chain);assert.equal(w.chunk-prev.chunk,p.phase==='P1'?1:-1);
   for(const id of w.firstParts)assert(map.get(id).deps.includes(prev.last));
   const writers=s.events.filter(e=>e.work===prev.id&&e.stage===(p.phase==='P1'?'S6':'S13'));
   const carry=s.buffers.find(b=>b.id===`carry${w.chain}`).ranges[0];assert.equal(carry.start,Math.min(...writers.map(e=>e.start)));assert.equal(carry.end,map.get(w.first).end);
  }
  if(p.phase==='P3')for(const w of p.works){const snap=s.buffers.find(b=>b.id===`dSnext${w.id}`).ranges[0];assert(snap.open);assert.equal(snap.end,s.end);assert(snap.end>map.get(w.release).end);}
 }
});
test('A5 early direct edges stream tiles and share only two acknowledged slots',()=>{
 for(const id of ['a5-p1','a5-p3']){
  const s=original.scenes.find(s=>s.id===id),map=new Map(s.events.map(e=>[e.id,e])),transfers=s.pipeline.directTransfers;
  assert.equal(transfers.length,24);assert.deepEqual([...new Set(transfers.map(t=>t.output))].sort(),(id==='a5-p1'?['RS','state_update']:['interR','Ystate']).sort());
  for(const t of transfers){
   assert.equal(t.slot,t.ticket%2);assert.equal(t.consumers.length,2);
   if(t.ticket>=2)assert.deepEqual(t.previousConsumers,transfers[t.ticket-2].consumers);
   for(const prev of t.previousConsumers){assert(map.get(t.producer).deps.includes(prev));assert(map.get(t.producer).start>=map.get(prev).end);}
   for(const [v,cid] of t.consumers.entries()){
    assert(map.get(cid).deps.includes(t.producer));
    const ranges=s.buffers.find(b=>b.id===`rx${v}-${t.slot}`).ranges;
    assert(ranges.some(r=>r.start===map.get(t.producer).start&&r.end===map.get(cid).end));
   }
  }
  for(let w=0;w<4;w++){
   const full=transfers.filter(t=>map.get(t.producer).work===w&&t.output===(id==='a5-p1'?'state_update':'Ystate'));
   assert.equal(full.length,4);assert(map.get(full[0].consumers[0]).start<map.get(full.at(-1).producer).end);
  }
 }
});
test('Removing slot, carry or exit synchronization is rejected even with valid timings',()=>{
 for(const mode of ['bank','carry','slot','drain']){
  const p=copy(),s=p.scenes.find(s=>s.id==='a5-p3'),map=new Map(s.events.map(e=>[e.id,e]));
  let id,dep;
  if(mode==='bank'||mode==='carry'){id=s.pipeline.works[2].firstParts[0];dep=s.pipeline.works[0][mode==='bank'?'release':'last'];}
  if(mode==='slot'){const t=s.pipeline.directTransfers[2];id=t.producer;dep=t.previousConsumers[1];}
  if(mode==='drain'){id=s.pipeline.drain;dep=s.pipeline.works[3].release;}
  map.get(id).deps=map.get(id).deps.filter(d=>d!==dep);delete map.get(id).depKinds[dep];
  assert(validatePlan(p).some(e=>e.includes('缺少')),mode);
 }
});
test('A5 slot wrap waits for both AIVs; first consumer starts before full production',()=>{
 const s=original.scenes.find(s=>s.id==='a5-direct'),map=new Map(s.events.map(e=>[e.id,e]));
 for(let i=2;i<4;i++)for(let v=0;v<2;v++){assert(map.get('c'+i).deps.includes(`v${v}-${i-2}`));assert(map.get('c'+i).start>=map.get(`v${v}-${i-2}`).end);}
 assert(map.get('v0-0').start<map.get('c3').end);assert.equal(s.buffers.length,4);
 const edges=original.design.resources.A5.direct_edges;assert.equal(edges.length,6);assert.equal(edges.reduce((n,e)=>n+e.payload_bytes,0),240*1024);
 assert.equal(original.design.resources.A3.bank_bytes,960*1024);assert.equal(original.design.resources.A5.bank_bytes,768*1024);
});
test('108 blank profiles preserve pending timings and match Python memory model',()=>{
 for(const expected of original.design.performance.results){const c=original.design.cases.find(c=>c.id===expected.case),a=expected.architecture==='ascend950'?'A5':'A3';oracle(evaluate(c,a,{},expected.strategy,1,false,original.design.resources[a]),expected);}
});
test('24 filled profiles match independent Python oracle, RAW and ragged tails',()=>{
 for(const f of fixtures){const c=original.design.cases.find(c=>c.id===f.case),a=f.arch==='ascend950'?'A5':'A3';oracle(evaluate(c,a,f.profile,f.strategy,f.clusters,f.raw,original.design.resources[a]),f.expected);}
});
test('Invalid rates / clusters fail; model success is never performance acceptance',()=>{
 const c=original.design.cases[2],r=original.design.resources.A3,p=fixtures[0].profile;
 for(const bad of [0,-1,NaN,Infinity,true])assert.throws(()=>evaluate(c,'A3',{...p,cube_fp32_flops_per_s:bad},'PHASE',1,false,r));
 for(const bad of [0,1.5,NaN])assert.throws(()=>evaluate(c,'A3',p,'PHASE',bad,false,r));
 assert.equal(evaluate(c,'A3',{...p,h200_us:{3:1e9}},'SEQ',1,false,r).verdict,'NOT_EXCLUDED_BY_MODEL; NOT_A_PERFORMANCE_PASS');
});
test('Missing deps, early readers, cycles, resource overlaps and occupied slots fail',()=>{
 let p=copy();p.scenes[0].events[0].deps=['missing'];assert(validatePlan(p).some(e=>e.includes('依赖 missing 不存在')));
 p=copy();p.scenes[0].events[1].start=.5;assert(validatePlan(p).some(e=>e.includes('才完成')));
 p=copy();p.scenes[0].events[0].deps=['S1'];assert(validatePlan(p).some(e=>e.includes('存在环')));
 p=copy();p.scenes[0].events[1].lane='vector';p.scenes[0].events[1].start=.5;assert(validatePlan(p).some(e=>e.includes('时间重叠')));
 p=copy();p.scenes.at(-1).buffers[0].ranges[1].start=0;assert(validatePlan(p).some(e=>e.includes('占用冲突')));
});
test('Malformed extension data returns errors instead of crashing',()=>{
 for(const bad of [null,[],{},true]){const p=copy();p.design=bad;assert(validatePlan(p).length>0);}
 let p=copy();p.design.resources.A5=null;assert(validatePlan(p).length>0);
 p=copy();p.design.cases=[null];assert(validatePlan(p).length>0);
 p=copy();p.design.settings={caseId:3,clusters:1,raw:false,profiles:{A3:{h200_us:[]}}};assert(validatePlan(p).length>0);
});
test('Generic schema-1 without design remains supported',()=>{
 const p=copy();delete p.design;p.scenes=p.scenes.slice(0,1);p.scenes[0].buffers=[];assert.deepEqual(validatePlan(p),[]);
 for(const bad of [null,[],{},true,{...p,scenes:[null]},{...p,scenes:[{...p.scenes[0],events:[null]}]}])assert(validatePlan(bad).length>0);
});
console.log(`PASS: ${checks.length} suites; 132 Python-model comparisons\n`+checks.join('\n'));
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const qa=process.env.CV_VIEWER_QA_DIR || path.join(__dirname,'artifacts');fs.mkdirSync(qa,{recursive:true});
const files=['plans/gdn2-design.json','generate_plan.py','phase_scenes.py','tests/model.test.cjs','tests/performance-fixtures.json','src/model.js','src/performance.js'];
fs.writeFileSync(path.join(qa,'model-report.json'),JSON.stringify({checks,python_comparisons:132,sourceHashes:Object.fromEntries(files.map(f=>[f,crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'..',f))).digest('hex')]))},null,2));
