(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const model = window.PipelineModel;
  const clone = value => JSON.parse(JSON.stringify(value));
  const embedded = JSON.parse($('initial-plan').textContent);
  const initialErrors = model.validatePlan(embedded);
  if (initialErrors.length) { showErrors(initialErrors); return; }
  const builtinText = JSON.stringify(embedded);
  let hash = 2166136261;
  for (let i = 0; i < builtinText.length; i++) hash = Math.imul(hash ^ builtinText.charCodeAt(i), 16777619);
  const storageKey = 'cv-pipeline-workbench-v1-' + (hash >>> 0).toString(16);
  let plan = clone(embedded);
  let state = {scene: plan.scenes[0].id, event: plan.scenes[0].initialEvent, start: plan.scenes[0].initialStart, zoom: 'all'};
  let sourceName = '内置方案', memoryOnly = false;
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) || 'null');
    if (saved && model.validatePlan(saved.plan).length === 0) {
      plan = saved.plan;
      if (saved.state && typeof saved.state === 'object') state = {...state, ...saved.state};
      sourceName = '本浏览器草稿';
    }
  } catch (_) { /* Corrupted or unavailable browser storage does not block the app. */ }
  let editorEventKey = '';
  const NS = 'http://www.w3.org/2000/svg';
  const color = {cube: 'var(--cube)', vector: 'var(--vector)', dma: 'var(--dma)', other: 'var(--muted)'};
  const format = value => Number(value.toPrecision(6)).toString();
  const currentScene = () => plan.scenes.find(scene => scene.id === state.scene) || plan.scenes[0];

  function showErrors(errors) {
    $('errors').hidden = !errors.length;
    $('errors').textContent = errors.length ? '未应用修改，保留当前方案：\n' + errors.slice(0, 30).map(e => '• ' + e).join('\n') + (errors.length > 30 ? `\n另有 ${errors.length - 30} 项错误。` : '') : '';
  }
  function report(message) {
    $('status').textContent = message + (memoryOnly ? ' 浏览器未允许本地存储，请导出 JSON 保存。' : ' 草稿保存在本浏览器；原始文件未被覆盖。');
  }
  function persist() {
    try { localStorage.setItem(storageKey, JSON.stringify({plan, state})); memoryOnly = false; }
    catch (_) { memoryOnly = true; report('当前修改在本次打开期间有效。'); }
  }
  function options(select, items, selected) {
    select.replaceChildren();
    for (const [value, label] of items) { const option = document.createElement('option'); option.value = value; option.textContent = label; select.appendChild(option); }
    select.value = selected;
  }
  const optionMeasure = document.createElement('canvas').getContext('2d');
  function refreshEventOptions() {
    const select = $('event-select'), style = getComputedStyle(select);
    optionMeasure.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    // Native select popups size themselves from their longest option. Keep every
    // row within the control width so selecting a long row cannot hide short ones.
    const available = Math.max(40, Math.min(480, select.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 28));
    function fit(value, width) {
      const chars = Array.from(value.replace(/\s+/g, ' ').trim());
      if (optionMeasure.measureText(chars.join('')).width <= width) return chars.join('');
      let low = 0, high = chars.length;
      while (low < high) {
        const middle = Math.ceil((low + high) / 2);
        if (optionMeasure.measureText(chars.slice(0, middle).join('') + '…').width <= width) low = middle;
        else high = middle - 1;
      }
      return chars.slice(0, low).join('') + '…';
    }
    select.replaceChildren();
    for (const event of currentScene().events) {
      const option = document.createElement('option'); option.value = event.id;
      const summary = event.label.filter(label => label !== event.id).join(' / ');
      option.textContent = fit(event.id + (summary ? ' · ' + summary : ''), available);
      option.title = event.id + '\n' + event.label.join(' / ');
      select.appendChild(option);
    }
    select.value = state.event;
  }
  function refreshControls() {
    const scene = currentScene(); state.scene = scene.id;
    if (!scene.events.some(event => event.id === state.event)) state.event = scene.initialEvent;
    if (!['auto', 'detail', 'all'].includes(state.zoom)) state.zoom = 'auto';
    if (!Number.isFinite(state.start)) state.start = scene.initialStart;
    $('plan-title').textContent = plan.title;
    $('plan-description').textContent = plan.description;
    document.title = plan.title + ' · C/V 流水工作台';
    options($('scene-select'), plan.scenes.map(s => [s.id, s.title]), state.scene);
    refreshEventOptions();
    $('zoom-select').value = state.zoom;
    $('scope').textContent = scene.scope;
    $('scene-notes').textContent = scene.notes;
    $('pipeline-guide').hidden = !scene.pipeline;
    $('work-nav').replaceChildren();
    if (scene.pipeline) {
      $('pipeline-caption').textContent = scene.pipeline.phase + ' · PHASE 策略内流水。点击 work 查看入口等待，点击依赖回溯数据 READY、bank FREE 或同链 carry；末尾为本 cluster drain 和全局 fence。';
      for (const work of scene.pipeline.works) {
        const button = document.createElement('button'); button.type = 'button';
        button.textContent = `w${work.id} · bank${work.bank} · ` + (work.chain == null ? `epoch ${work.epoch}` : `链${work.chain}/chunk${work.chunk}`);
        button.dataset.workId = work.id;
        button.onclick = () => selectEvent(work.firstParts[0], true);
        $('work-nav').appendChild(button);
      }
      for (const [id, label] of [[scene.pipeline.drain, '查看 drain'], [scene.pipeline.exit, '查看阶段 fence']]) {
        const button = document.createElement('button'); button.type = 'button'; button.textContent = label;
        button.onclick = () => selectEvent(id, true); $('work-nav').appendChild(button);
      }
    }
    $('json-source').value = JSON.stringify(plan, null, 2);
    window.DesignPanel.render(plan, scene, () => { $('json-source').value = JSON.stringify(plan, null, 2); persist(); }, id => selectEvent(id, true));
    editorEventKey = '';
    draw();
  }
  function applyPlan(candidate, label) {
    const errors = model.validatePlan(candidate);
    if (errors.length) { showErrors(errors); return false; }
    plan = clone(candidate);
    showErrors([]); refreshControls(); persist(); report(label + '，排程检查通过。');
    return true;
  }
  function updateEditor(scene, event) {
    const key = scene.id + '/' + event.id;
    if (editorEventKey === key) return;
    editorEventKey = key;
    $('edit-id').value = event.id;
    options($('edit-lane'), scene.lanes.map(lane => [lane.id, lane.label + ' / ' + lane.detail]), event.lane);
    $('edit-start').value = event.start; $('edit-end').value = event.end;
    $('edit-label-1').value = event.label[0]; $('edit-label-2').value = event.label[1] || '';
    $('edit-formula').value = event.formula; $('edit-deps').value = event.deps.join(', ');
    $('edit-signal-kind').value = event.signal ? event.signal.kind : '';
    $('edit-signal-name').value = event.signal ? event.signal.name : '';
  }
  function el(tag, attributes, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attributes || {})) node.setAttribute(key, String(value));
    if (parent) parent.appendChild(node);
    return node;
  }
  function text(parent, x, y, value, anchor = 'start', className = '') {
    const node = el('text', {x, y, 'text-anchor': anchor, class: className}, parent); node.textContent = value; return node;
  }
  function fitText(node, available) {
    if (available < 12) { node.textContent = ''; return; }
    const original = node.textContent;
    if (node.getComputedTextLength() <= available) return;
    let low = 0, high = original.length;
    while (low < high) {
      const middle = Math.ceil((low + high) / 2); node.textContent = original.slice(0, middle) + '…';
      if (node.getComputedTextLength() <= available) low = middle; else high = middle - 1;
    }
    node.textContent = low ? original.slice(0, low) + '…' : '';
  }
  function path(parent, d, stroke, width = 1, arrow = false) {
    return el('path', {d, fill: 'none', stroke, 'stroke-width': width, ...(arrow ? {'marker-end': 'url(#dependency-arrow)'} : {})}, parent);
  }
  function dimensions(scene) {
    const width = Math.max(250, Math.floor($('timeline').getBoundingClientRect().width));
    const left = width < 480 ? 88 : 138, right = 16;
    const suggested = Math.max(3, Math.floor((width - left - right) / (state.zoom === 'detail' ? 105 : 62)));
    const span = state.zoom === 'all' ? scene.end : Math.min(scene.end, suggested);
    return {width, left, right, span};
  }
  function selectEvent(id, focus) {
    const scene = currentScene(), event = scene.events.find(item => item.id === id);
    if (!event) return;
    state.event = id; $('event-select').value = id;
    if (focus) {
      const {span} = dimensions(scene);
      state.start = Math.max(0, Math.min(scene.end - span, event.start - span / 3));
    }
    draw(); persist();
  }
  function draw() {
    const scene = currentScene();
    const eventMap = new Map(scene.events.map(event => [event.id, event]));
    const selected = eventMap.get(state.event) || scene.events[0]; state.event = selected.id;
    const laneIndex = new Map(scene.lanes.map((lane, index) => [lane.id, index]));
    const {width: W, left, right, span} = dimensions(scene);
    state.start = Math.max(0, Math.min(scene.end - span, state.start));
    const start = state.start, end = start + span, x = time => left + (time - start) / span * (W - left - right);
    $('time-window').max = String(Math.max(0, scene.end - span));
    $('time-window').step = String(Math.max(scene.end / 1000, 0.001));
    $('time-window').value = String(start); $('time-window').disabled = span === scene.end;
    $('time-range').textContent = `${format(start)} — ${format(end)} / ${format(scene.end)} ${plan.timeUnit}`;
    $('selected-title').textContent = selected.formula;
    $('event-select').title = selected.id + '\n' + selected.label.join(' / ');
    $('selected-meta').textContent = `${selected.id} · ${scene.lanes[laneIndex.get(selected.lane)].label} · ${format(selected.start)} → ${format(selected.end)}` + (selected.signal ? ' · ' + selected.signal.name + '（完成时发布）' : '');
    $('selected-deps').replaceChildren();
    const lead = document.createElement('span'); lead.textContent = selected.deps.length ? '直接依赖：' : '直接依赖：入口条件或本图以外的数据'; $('selected-deps').appendChild(lead);
    for (const dep of selected.deps) {
      const button = document.createElement('button'); button.type = 'button';
      button.dataset.dependencyId = dep;
      button.textContent = dep + (selected.depKinds?.[dep] ? ' · ' + selected.depKinds[dep] : '');
      button.title = eventMap.get(dep).formula;
      button.addEventListener('click', () => selectEvent(dep, true)); $('selected-deps').appendChild(button);
    }
    $('selected-sync').replaceChildren(); $('selected-sync').hidden = !selected.sync;
    if (selected.sync) for (const [key, label] of [['wait','等待'],['publish','发布'],['release','释放与保留']]) {
      if (!selected.sync[key]) continue;
      const row = document.createElement('div'), title = document.createElement('strong'); title.textContent = label+'：';
      row.appendChild(title); row.appendChild(document.createTextNode(selected.sync[key])); $('selected-sync').appendChild(row);
    }
    updateEditor(scene, selected);
    const top = 56, rowHeight = 76, barHeight = 50;
    const bufferTop = top + scene.lanes.length * rowHeight + 42;
    const H = bufferTop + scene.buffers.length * 40 + 38;
    $('timeline').replaceChildren();
    const svg = el('svg', {class: 'timeline-svg', viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': scene.title + '：按时间排列的计算、搬运、依赖和缓冲占用。可通过上方任务选择框选择每个任务。'}, $('timeline'));
    const defs = el('defs', {}, svg);
    const marker = el('marker', {id: 'dependency-arrow', viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 5, markerHeight: 5, orient: 'auto'}, defs);
    el('path', {d: 'M0 0 L8 4 L0 8 Z', fill: 'var(--ready)'}, marker);
    const clip = el('clipPath', {id: 'timeline-clip'}, defs); el('rect', {x: left, y: 42, width: W - left - right, height: H - 70}, clip);
    fitText(text(svg, left, 19, '执行时间 → · ' + plan.timeUnit), W - left - right);
    // Adaptive ticks support both schematic integers and fractional measured times.
    const rawStep = span / Math.max(2, Math.floor((W - left - right) / 65));
    const power = 10 ** Math.floor(Math.log10(rawStep));
    const tick = [1, 2, 5, 10].map(value => value * power).find(value => value >= rawStep) || rawStep;
    for (let i = Math.ceil(start / tick); i * tick <= end + tick * 1e-6; i++) {
      const time = i * tick, px = x(time);
      path(svg, `M${px} 43 V${bufferTop - 25}`, 'var(--line)', 0.6);
      const anchor = px > W - 35 ? 'end' : (px < left + 10 ? 'start' : 'middle');
      text(svg, px, 38, format(time), anchor);
    }
    scene.lanes.forEach((lane, index) => {
      const y = top + index * rowHeight;
      fitText(text(svg, 8, y + 20, lane.label, 'start', 'lane-label'), left - 16);
      const detail = text(svg, 8, y + 39, lane.detail); fitText(detail, left - 16);
      const title = el('title', {}, detail); title.textContent = lane.detail;
      path(svg, `M${left} ${y + barHeight + 12} H${W - right}`, 'var(--line)', 0.6);
    });
    const plot = el('g', {'clip-path': 'url(#timeline-clip)'}, svg);
    const ancestors = model.ancestors(scene, selected.id);
    for (const event of scene.events) {
      if (event.end <= start || event.start >= end) continue;
      const lane = scene.lanes[laneIndex.get(event.lane)], y = top + laneIndex.get(event.lane) * rowHeight;
      const bx = x(Math.max(event.start, start)) + 2, bw = Math.max(1, x(Math.min(event.end, end)) - bx - 2);
      const group = el('g', {class: 'event', 'data-event-id': event.id}, plot);
      const title = el('title', {}, group); title.textContent = `${event.id} · ${event.formula}\n${event.start} → ${event.end}` + (event.signal ? '\n' + event.signal.name : '');
      el('rect', {class: 'event-fill', x: bx, y, width: bw, height: barHeight, rx: 3, fill: color[lane.kind], 'fill-opacity': event.id === selected.id ? 0.36 : ancestors.has(event.id) ? 0.23 : 0.13}, group);
      if (event.id === selected.id) path(group, `M${bx} ${y + barHeight + 3} H${bx + bw}`, 'var(--fg)', 2);
      if (bw > 25) event.label.forEach((label, index) => fitText(text(group, bx + bw / 2, y + 20 + index * 18, label, 'middle'), bw - 8));
      group.addEventListener('click', () => selectEvent(event.id, false));
      if (event.signal && event.end <= end) {
        const sx = x(event.end) - 3, sy = y + barHeight + 8;
        if (event.signal.kind === 'free') el('rect', {x: sx - 3, y: sy - 3, width: 6, height: 6, fill: 'var(--fg)'}, plot);
        else el('path', {d: `M${sx} ${sy - 4} l4 4 l-4 4 l-4 -4 Z`, fill: 'var(--ready)'}, plot);
      }
    }
    const arrows = el('g', {'pointer-events': 'none'}, plot);
    for (const id of ancestors) for (const dep of eventMap.get(id).deps) {
      const event = eventMap.get(id), producer = eventMap.get(dep);
      if (event.start < start || producer.end > end) continue;
      const sx = x(Math.max(start, producer.end)) - 3, tx = x(Math.min(end, event.start)) + 3;
      const sy = top + laneIndex.get(producer.lane) * rowHeight + barHeight / 2;
      const ty = top + laneIndex.get(event.lane) * rowHeight + barHeight / 2;
      if (producer.lane === event.lane) {
        const bridge = sy - barHeight / 2 - 6;
        path(arrows, `M${sx} ${sy} V${bridge} H${tx} V${ty}`, 'var(--ready)', 1.3, true);
      } else {
        const bend = (sx + tx) / 2;
        path(arrows, `M${sx} ${sy} H${bend} V${ty} H${tx}`, 'var(--ready)', 1.3, true);
      }
    }
    fitText(text(svg, 8, bufferTop - 15, '缓冲占用', 'start', 'lane-label'), left - 16);
    scene.buffers.forEach((buffer, index) => {
      const y = bufferTop + index * 40;
      const label = text(svg, 8, y + 19, buffer.label); fitText(label, left - 16);
      const title = el('title', {}, label); title.textContent = buffer.label;
      el('rect', {x: left, y: y + 3, width: W - left - right, height: 24, fill: 'var(--track)'}, svg);
      for (const range of buffer.ranges) {
        if (range.end <= start || range.start >= end) continue;
        const bx = x(Math.max(range.start, start)), bw = x(Math.min(range.end, end)) - bx;
        const group = el('g', {}, svg);
        const tooltip = el('title', {}, group); tooltip.textContent = `${buffer.label} · ${range.label} · ${range.start} → ${range.end}` + (range.open ? '；图末仍未释放' : '；结束时该缓冲可覆盖');
        el('rect', {x: bx, y: y + 3, width: bw, height: 24, fill: 'var(--dma)', 'fill-opacity': 0.22}, group);
        if (bw > 28) fitText(text(group, bx + bw / 2, y + 19, range.label, 'middle'), bw - 10);
        if (range.end <= end && !range.open) el('rect', {x: x(range.end) - 3, y: y + 11, width: 6, height: 6, fill: 'var(--fg)'}, group);
        if (range.open && range.end <= end) text(group, x(range.end) - 5, y + 20, '…', 'end');
      }
    });
    fitText(text(svg, 8, H - 10, 'FREE 只释放标记的缓冲；GM、UB、L0C 各自保护。'), W - 16);
  }

  function safeName(name) { return name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '-').slice(0, 100) || 'pipeline'; }
  function download(content, mime, filename) {
    const url = URL.createObjectURL(new Blob([content], {type: mime}));
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = filename;
    document.body.appendChild(anchor); anchor.click(); anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
  }
  $('scene-select').addEventListener('change', () => {
    state.scene = $('scene-select').value;
    const scene = currentScene(); state.event = scene.initialEvent; state.start = scene.initialStart;
    state.zoom = scene.initialZoom || 'all';
    refreshControls(); persist();
  });
  $('event-select').addEventListener('change', () => selectEvent($('event-select').value, true));
  $('event-select').addEventListener('focus', refreshEventOptions);
  $('event-select').addEventListener('pointerdown', refreshEventOptions);
  $('zoom-select').addEventListener('change', () => { state.zoom = $('zoom-select').value; draw(); persist(); });
  $('time-window').addEventListener('input', () => { state.start = Number($('time-window').value); draw(); persist(); });
  $('import-plan').addEventListener('click', () => $('plan-file').click());
  $('plan-file').addEventListener('change', async () => {
    const file = $('plan-file').files[0]; if (!file) return;
    try {
      if (file.size > 5 * 1024 * 1024) throw new Error('方案文件超过 5 MiB，请拆分为多个方案。');
      const imported = JSON.parse((await file.text()).replace(/^\uFEFF/, ''));
      applyPlan(imported, '已导入 ' + file.name);
    } catch (error) { showErrors(['读取失败：' + error.message]); }
    $('plan-file').value = '';
  });
  $('export-plan').addEventListener('click', () => {
    download(JSON.stringify(plan, null, 2) + '\n', 'application/json;charset=utf-8', safeName(plan.id) + '.json');
    report('已请求保存当前方案 JSON');
  });
  $('export-html').addEventListener('click', () => {
    const documentCopy = document.documentElement.cloneNode(true);
    documentCopy.querySelector('#initial-plan').textContent = JSON.stringify(plan).replace(/</g, '\\u003c');
    documentCopy.querySelector('#timeline').replaceChildren();
    documentCopy.querySelector('#errors').textContent = ''; documentCopy.querySelector('#errors').hidden = true;
    documentCopy.querySelector('#json-source').textContent = '';
    for (const detail of documentCopy.querySelectorAll('details')) detail.removeAttribute('open');
    download('<!doctype html>\n' + documentCopy.outerHTML, 'text/html;charset=utf-8', safeName(plan.id) + '-viewer.html');
    report('已请求保存内含当前方案的独立 HTML 程序');
  });
  $('event-form').addEventListener('submit', event => {
    event.preventDefault();
    const candidate = clone(plan), scene = candidate.scenes.find(s => s.id === state.scene);
    const task = scene.events.find(item => item.id === state.event);
    task.lane = $('edit-lane').value;
    task.start = Number($('edit-start').value); task.end = Number($('edit-end').value);
    task.label = [$('edit-label-1').value.trim(), $('edit-label-2').value.trim()].filter(Boolean);
    task.formula = $('edit-formula').value.trim();
    task.deps = $('edit-deps').value.split(/[,，\n]/).map(item => item.trim()).filter(Boolean);
    const kind = $('edit-signal-kind').value;
    task.signal = kind ? {kind, name: $('edit-signal-name').value.trim()} : null;
    applyPlan(candidate, '已更新任务 ' + task.id);
  });
  $('reset-event').addEventListener('click', () => { editorEventKey = ''; draw(); showErrors([]); });
  $('apply-json').addEventListener('click', () => {
    try { applyPlan(JSON.parse($('json-source').value), '已应用完整方案'); }
    catch (error) { showErrors(['JSON 语法错误：' + error.message]); }
  });
  $('reset-json').addEventListener('click', () => { $('json-source').value = JSON.stringify(plan, null, 2); showErrors([]); });
  let lastWidth = 0;
  new ResizeObserver(entries => { const width = Math.floor(entries[0].contentRect.width); if (width !== lastWidth) { lastWidth = width; draw(); } }).observe($('timeline'));
  new ResizeObserver(() => refreshEventOptions()).observe($('event-select'));
  refreshControls(); report(sourceName + '已加载，排程检查通过。');
})();
