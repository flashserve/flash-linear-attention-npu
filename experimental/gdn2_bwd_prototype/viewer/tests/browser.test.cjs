// Set PLAYWRIGHT_MODULE to an installed package; the offline app itself has no dependencies.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url'),{chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root=path.resolve(__dirname,'..'),plan=require('../plans/gdn2-design.json');
const qa=process.env.CV_VIEWER_QA_DIR || path.join(root,'tests/artifacts');fs.mkdirSync(qa,{recursive:true});
(async()=>{
 const channel=process.env.BROWSER_CHANNEL || 'msedge';
 const browser=await chromium.launch({headless:true,args:['--disable-gpu'],...(channel==='chromium'?{}:{channel})});
 try {
  const context=await browser.newContext({viewport:{width:1440,height:1100},acceptDownloads:true}),errors=[],remote=[],geometry=[];
  context.on('page',p=>p.on('pageerror',e=>errors.push(String(e))));
  context.on('request',r=>{if(/^https?:/.test(r.url()))remote.push(r.url());});await context.route(/^https?:/,route=>route.abort());
  const page=await context.newPage();await page.goto(pathToFileURL(path.join(root,'dist/pipeline-viewer.html')).href);
  await page.locator('#timeline svg').waitFor();await page.evaluate(()=>localStorage.clear());await page.reload();
  assert((await page.locator('#model-result').innerText()).includes('待补参数'));assert((await page.locator('#model-result').innerText()).includes('8.5 GiB'));
  for(const width of [1440,768,320]){
   await page.setViewportSize({width,height:1100});
   for(const s of plan.scenes){await page.locator('#scene-select').selectOption(s.id);
    for(const zoom of ['auto','all','detail']){await page.locator('#zoom-select').selectOption(zoom);
     const g=await page.locator('#timeline').evaluate(root=>{const svg=root.querySelector('svg'),b=svg.getBoundingClientRect();return {overflow:[...svg.querySelectorAll('text')].filter(t=>{const x=t.getBoundingClientRect();return x.left<b.left-1||x.right>b.right+1;}).map(t=>t.textContent),horizontal:document.documentElement.scrollWidth>innerWidth+1};});
     assert.deepEqual(g.overflow,[]);assert.equal(g.horizontal,false);geometry.push({width,scene:s.id,zoom,...g});
    }
   }
  }
  // New phase views: task navigation, typed synchronization and slot acknowledgements.
  await page.setViewportSize({width:1440,height:1100});
  for(const s of plan.scenes.filter(s=>s.pipeline)){
   await page.locator('#scene-select').selectOption(s.id);assert.equal(await page.locator('#work-nav [data-work-id]').count(),4);
   await page.locator('#work-nav [data-work-id="2"]').click();
   assert.equal(await page.locator('#event-select').inputValue(),s.pipeline.works[2].firstParts[0]);
   assert((await page.locator('#selected-deps').innerText()).includes('bank 复用 FREE'));assert(await page.locator('#selected-sync').isVisible());
   if(['P1','P3'].includes(s.pipeline.phase)){
    assert((await page.locator('#selected-deps').innerText()).includes('同链状态 carry'));
    await page.locator(`#selected-deps [data-dependency-id="${s.pipeline.works[0].last}"]`).click();
    assert.equal(await page.locator('#event-select').inputValue(),s.pipeline.works[0].last);
   }
   if(s.pipeline.directTransfers.length){
    const t=s.pipeline.directTransfers[2];await page.locator('#event-select').selectOption(t.producer);
    for(const dep of t.previousConsumers)assert.equal(await page.locator(`#selected-deps [data-dependency-id="${dep}"]`).count(),1);
    assert((await page.locator('#selected-sync').innerText()).includes('两侧 FREE'));
   }
  }
  for(const id of ['a3-p1','a5-p1','a5-p3']){
   const s=plan.scenes.find(s=>s.id===id);await page.locator('#scene-select').selectOption(id);
   if(id==='a3-p1')await page.locator('#zoom-select').selectOption('all');
   else await page.locator('#event-select').selectOption(s.pipeline.directTransfers[2].producer);
   await page.locator('section[aria-label="流水查看器"]').screenshot({path:path.join(qa,id+'-pipeline.png')});
  }
  await page.setViewportSize({width:320,height:1100});
  await page.locator('#scene-select').selectOption('a5-p3');await page.locator('#work-nav [data-work-id="2"]').click();
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1),false);
  await page.locator('section[aria-label="流水查看器"]').screenshot({path:path.join(qa,'p3-mobile.png')});
  await page.locator('#scene-select').selectOption('a5-direct');
  await page.evaluate(()=>document.querySelectorAll('#design-panel details, #model-panel details').forEach(d=>d.open=true));
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1),false);await page.screenshot({path:path.join(qa,'a5-mobile.png'),fullPage:true});
  await page.setViewportSize({width:1440,height:1100});await page.evaluate(()=>document.querySelectorAll('details').forEach(d=>d.open=false));await page.locator('#zoom-select').selectOption('all');
  await page.locator('#event-select').selectOption('c2');await page.locator('#timeline [data-event-id="c2"]').click();assert((await page.locator('#selected-title').innerText()).includes('两个'));
  assert.equal(await page.locator('#selected-deps button').count(),3);await page.locator('#selected-deps button').filter({hasText:'v1-0'}).click();assert.equal(await page.locator('#event-select').inputValue(),'v1-0');
  await page.locator('#direct-details summary').click();assert.equal(await page.locator('#direct-table tbody tr').count(),6);await page.screenshot({path:path.join(qa,'a5-direct-desktop.png'),fullPage:true});
  await page.locator('#scene-select').selectOption('a3-seq');assert((await page.locator('#model-result').innerText()).includes('4 GiB'));
  await page.locator('#model-case').selectOption('27');assert((await page.locator('#case-notes').innerText()).includes('原表差异'));await page.locator('#model-case').selectOption('3');await page.locator('#rate-editor summary').click();
  const rates={cube_fp32_flops_per_s:'10',vector_pair_exp_elements_per_s:'100',gm_interface_bytes_per_s:'500',scan_forward_us_per_chunk:'2',scan_backward_us_per_chunk:'3',launch_us:'4',barrier_us:'2'};
  for(const [k,v] of Object.entries(rates))await page.locator('#rate-'+k).fill(v);
  await page.locator('#model-h200').fill('1000');await page.locator('#model-source').fill('浏览器合成检查，非设备测量');
  assert(!(await page.locator('#model-result').innerText()).includes('待补参数'));assert((await page.locator('#model-result').innerText()).includes('目标低于模型估算'));
  await page.locator('#model-clusters').fill('4');await page.locator('#model-raw').check();await page.locator('#rate-cube_fp32_flops_per_s').fill('0');assert((await page.locator('#model-error').innerText()).includes('正数'));
  await page.locator('#rate-cube_fp32_flops_per_s').fill('10');assert.equal(await page.locator('#model-error').innerText(),'');await page.reload();assert.equal(await page.locator('#model-clusters').inputValue(),'4');assert(await page.locator('#model-raw').isChecked());
  await page.locator('#scene-select').selectOption('a5-seq');assert((await page.locator('#model-result').innerText()).includes('待补参数'));await page.locator('#scene-select').selectOption('a3-phase');
  await page.locator('#stage-catalog button').filter({hasText:/^S1$/}).click();assert.equal(await page.locator('#event-select').inputValue(),'S1');await page.locator('#task-editor summary').click();
  const changed='测试修改：Y=A E，U=A Z';await page.locator('#edit-formula').fill(changed);await page.locator('#event-form button[type=submit]').click();assert.equal(await page.locator('#selected-title').innerText(),changed);
  await page.locator('#edit-start').fill('0.5');await page.locator('#event-form button[type=submit]').click();assert((await page.locator('#errors').innerText()).includes('S0 在 1 才完成'));await page.reload();assert.equal(await page.locator('#selected-title').innerText(),changed);
  const jsonEvent=page.waitForEvent('download');await page.locator('#export-plan').click();const jsonPath=path.join(qa,'exported-plan.json');await (await jsonEvent).saveAs(jsonPath);
  const exported=JSON.parse(fs.readFileSync(jsonPath,'utf8'));assert.equal(exported.scenes[0].events.find(e=>e.id==='S1').formula,changed);assert.equal(exported.design.settings.profiles.A3.h200_us['3'],1000);
  const htmlEvent=page.waitForEvent('download');await page.locator('#export-html').click();const htmlPath=path.join(qa,'exported-viewer.html');await (await htmlEvent).saveAs(htmlPath);
  const second=await context.newPage();await second.goto(pathToFileURL(htmlPath).href);await second.locator('#timeline svg').waitFor();await second.locator('#event-select').selectOption('S1');assert.equal(await second.locator('#selected-title').innerText(),changed);assert.equal(await second.locator('#model-clusters').inputValue(),'4');await second.close();
  for(const bad of ['{broken',JSON.stringify({...plan,design:{}})]){await page.locator('#plan-file').setInputFiles({name:'bad.json',mimeType:'application/json',buffer:Buffer.from(bad)});assert(await page.locator('#errors').isVisible());assert.equal(await page.locator('#selected-title').innerText(),changed);}
  const arbitrary=JSON.parse(JSON.stringify(plan));delete arbitrary.design;arbitrary.id='generic';arbitrary.title='通用离线方案';arbitrary.scenes=arbitrary.scenes.slice(0,1);arbitrary.scenes[0].events[0].formula='<img src=x onerror="window.bad=true">';
  await page.locator('#plan-file').setInputFiles({name:'generic.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(arbitrary))});await page.locator('#event-select').selectOption('S0');assert.equal(await page.locator('#selected-title img').count(),0);assert.equal(await page.evaluate(()=>window.bad),undefined);assert(await page.locator('#design-panel').isHidden());
  await page.locator('#json-editor summary').click();arbitrary.title='JSON 编辑成功';await page.locator('#json-source').fill(JSON.stringify(arbitrary));await page.locator('#apply-json').click();assert.equal(await page.locator('#plan-title').innerText(),'JSON 编辑成功');
  await page.locator('#plan-file').setInputFiles(path.join(root,'plans/gdn2-design.json'));await page.locator('#scene-select').selectOption('a5-phase');await page.locator('#zoom-select').selectOption('all');await page.emulateMedia({colorScheme:'dark'});await page.screenshot({path:path.join(qa,'a5-overview-dark.png'),fullPage:true});
  assert.deepEqual(errors,[]);assert.deepEqual(remote,[]);
  fs.writeFileSync(path.join(qa,'browser-report.json'),JSON.stringify({html_sha256:require('node:crypto').createHash('sha256').update(fs.readFileSync(path.join(root,'dist/pipeline-viewer.html'))).digest('hex'),errors,remote,geometry,checks:[`${plan.scenes.length} scenes / 3 widths / 3 zooms`,'P0-P3 work navigation and carry dependency links','A5 two-sided slot dependencies and synchronization panel','resource table','case diagnostics','parameter inputs / rejection / reload','architecture profiles isolated','stage navigation','edit / invalid rollback','JSON and HTML export incl model parameters','invalid imports','generic schema-1','text-only formulas','JSON editor','dark mode']},null,2));
  console.log(`PASS: ${geometry.length} responsive views, P0-P3 synchronization, offline workflows, exports, and persistence.`);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
