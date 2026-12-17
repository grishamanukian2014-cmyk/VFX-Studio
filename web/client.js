(() => {
'use strict';
const $ = id => document.getElementById(id), api = '/api/v1';
const roles = ['source', 'mask', 'depth', 'edges', 'reference', 'end_frame'];
const fields = ['prompt', 'negative_prompt', 'width', 'height', 'frames', 'fps', 'steps', 'guidance', 'seed', 'dtype'];
let mode = 'source', media = {}, backends = [], selected = '', engine = null, active = null, busyUploads = 0, submitting = false;
let sizeProblem = '';
let edgeActive = null, edgeBusy = false, edgePreviewBusy = false;
let clientReady = false;
let trackingAsset = null, announcedTrackingSource = '';
let trackingSelectionRevision = 0;
let blenderSequence = 0;
let displayedJob = null, resuming = null, historyResumeButtons = [], jobDisplayRevision = 0;
let cpuOffloadPreferred = true;
const pendingBlender = new Map(), lastBlenderAssets = new Map();
const error = (id, text) => { $(id).textContent = text || ''; $(id).hidden = !text; };
async function request(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(Array.isArray(body.detail) ? body.detail.map(e => e.msg).join('\n') : body.detail || `Ошибка HTTP ${response.status}`);
  }
  return response.json();
}
function notify(text) { $('toast').textContent = text; $('toast').hidden = false; setTimeout(() => $('toast').hidden = true, 5000); }
function settings() {
  const value = {};
  for (const key of fields) if (key !== 'dtype') value[key] = ['prompt', 'negative_prompt'].includes(key) ? $(key).value : Number($(key).value);
  value.backend = selected;
  value.chunk_seconds = Number(document.getElementById('chunk-seconds').value);
  value.options = engine?.options?.dtype ? {dtype: $('dtype').value} : {};
  if (supportsCpuOffload()) value.options.cpu_offload = cpuOffloadPreferred;
  value.black_generates = $('black_generates').checked;
  value.match_source = $('match-source').checked;
  value.inputs = {source: mode === 'source' || engine?.source_with_controls ? media.source?.id || null : null,
    mask: mode === 'source' || engine?.source_with_controls ? media.mask?.id || null : null,
    references: media.reference ? [media.reference.id] : [], end_frame:media.end_frame?.id || null, controls: {}};
  if (mode !== 'source' && media[mode]) value.inputs.controls[mode] = media[mode].id;
  return value;
}
function project() { return {version: 2, settings: settings(), media, tracking:trackingAsset, mode, auto_size: $('auto-size').checked}; }
function persist() { try { localStorage.setItem('vfx-project', JSON.stringify(project())); } catch {} }
function supportsCpuOffload() {
  return (engine || backends.find(item => item.id === selected))?.options?.cpu_offload?.type === 'boolean';
}
function showCpuOffload() {
  const toggle = $('cpu_offload');
  if (!toggle) return;
  const supported = supportsCpuOffload();
  toggle.checked = cpuOffloadPreferred;
  toggle.disabled = !engine || !supported;
  $('cpu-offload-warning').hidden = !supported || cpuOffloadPreferred;
  const option = (engine || backends.find(item => item.id === selected))?.options?.cpu_offload;
  $('cpu-offload-warning').textContent = typeof option?.warning === 'string' ? option.warning :
    'Разгрузка GPU на CPU отключена. Модель будет занимать существенно больше VRAM; для запуска может потребоваться видеокарта с большей памятью.';
  $('cpu-offload-note').textContent = supported ?
    'Для следующей генерации. Сохраняется с проектом; продолжение использует прежний режим задачи.' :
    'Выбранный движок не предоставляет переключатель разгрузки GPU на CPU.';
}
function action() {
  const operationBusy = !!active || !!busyUploads || submitting || !!resuming;
  $('generate').disabled = !engine?.ready || operationBusy || !!sizeProblem;
  $('resume-generation').disabled = operationBusy;
  historyResumeButtons.forEach(button => button.disabled = operationBusy);
  $('generate-hint').textContent = active ? 'Задача выполняется' : busyUploads ? 'Импортируем материалы…' : resuming ? 'Продолжаем сохранённую задачу…' : submitting ? 'Отправляем задачу…' : sizeProblem || (!engine?.ready ? 'Проверьте файлы модели и вычислительную среду' : engine.successful_run ? 'Можно запускать генерацию' : 'Файлы готовы. Полная генерация на GPU ещё не проверена.');
  flushBlenderImport();
}
function syncFileSize() {
  const file = (mode === 'source' ? media.source || media.mask : media[mode]) || media.reference || media.end_frame;
  const automatic = $('auto-size').checked && !!file;
  const multiple = engine?.dimension_multiple || 1;
  sizeProblem = '';
  $('size-rule').textContent = multiple > 1 ? `шаг ${multiple} px` : 'px';
  for (const key of ['width', 'height']) { $(key).disabled = automatic; $(key).step = multiple; }
  document.querySelectorAll('[data-size]').forEach(b => b.disabled = automatic);
  if (automatic) {
    const size = window.VFXSizing.fromFile(file.width, file.height, multiple, +$('width').max, +$('height').max);
    if (size) {
      $('width').value = size.width; $('height').value = size.height;
      const changed = size.width !== file.width || size.height !== file.height;
      $('size-source').textContent = `${file.name}: ${file.width} × ${file.height}${changed ? ` → ${size.width} × ${size.height}. Подогнано под ограничения модели и приложения.` : '. Размер взят из файла.'}`;
    } else {
      sizeProblem = 'Пропорции файла не подходят для доступного диапазона размеров.';
      $('size-source').textContent = sizeProblem;
    }
  } else {
    $('size-source').textContent = $('auto-size').checked ? 'Импортируйте видео — размер определится автоматически.' : 'Размер задан вручную.';
  }
  syncTimeline(); format();
  action();
}
function syncTimeline() {
  const video = mode === 'source' ? media.source : media[mode];
  const automatic = $('match-source').checked && !!video;
  $('frames').disabled = $('fps').disabled = automatic;
  if (automatic) {
    $('frames').value = engine?.fixed_fps ? Math.ceil(video.frames*engine.fixed_fps/video.fps-1e-7) : video.frames; $('fps').value = engine?.fixed_fps || video.fps;
    $('timeline-source').textContent = `${video.frames} кадров · ${Number(video.fps.toFixed(4))} FPS · ${(video.frames/video.fps).toFixed(2)} с. Вся длина, с обработкой частями.`;
  } else {
    $('timeline-source').textContent = $('match-source').checked ? 'Импортируйте видео, чтобы взять всю его длину.' : 'Укажите нужное число кадров. Видео обрабатывается частями; время растёт с длиной.';
  }
}
function format() {
  const w = +$('width').value, h = +$('height').value, frames = +$('frames').value, fps = +$('fps').value;
  $('canvas-format').textContent = `${w} × ${h} · ${frames} кадров · ${(frames/fps).toFixed(2)} с`;
  $('char-count').textContent = $('prompt').value.length;
  $('steps-value').textContent = $('steps').value;
  $('mask-polarity').textContent = $('black_generates').checked ? 'ЧЁРНОЕ — ГЕНЕРАЦИЯ' : 'БЕЛОЕ — ГЕНЕРАЦИЯ';
  document.querySelectorAll('[data-size]').forEach(b => b.classList.toggle('selected', b.dataset.size === `${w},${h}`));
  persist();
}
function setMode(value) {
  mode = value;
  document.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('selected', b.dataset.mode === mode));
  for (const role of ['source', 'mask', 'depth', 'edges']) document.querySelector(`[data-role="${role}"]`).hidden = !(mode === 'source' ? ['source', 'mask'].includes(role) : role === mode || (engine?.source_with_controls && ['source','mask'].includes(role)));
  syncFileSize();
}
function renderMedia(role) {
  const card = document.querySelector(`[data-role="${role}"]`), item = media[role];
  card.querySelector('.remove').hidden = !item;
  card.querySelector('img').hidden = !item;
  card.querySelector('.upload-icon').hidden = !!item;
  if (item) {
    card.querySelector('img').src = item.thumbnail;
    card.querySelector('.file-info').textContent = item.name;
    card.querySelector('.file-info').title = `${item.width} × ${item.height}`;
  } else {
    card.querySelector('img').removeAttribute('src');
    card.querySelector('.file-info').textContent = role === 'reference' ? 'Добавьте изображение персонажа или сцены' : role === 'end_frame' ? 'К какому изображению должно прийти видео' : 'Перетащите или выберите файл';
    $('file-'+role).value = '';
  }
}

function edgeSettings() {
  const number = id => Number($(id).value);
  const end = $('edge-end').value.trim();
  return {source: media.source?.id || null, frame: number('edge-frame'), low:number('edge-low'), high:number('edge-high'),
    blur:number('edge-blur'), sigma:number('edge-sigma'), aperture:number('edge-aperture'), l2:$('edge-l2').checked,
    contrast:number('edge-contrast'), brightness:number('edge-brightness'), clahe:$('edge-clahe').checked,
    clahe_clip:number('edge-clahe-clip'), thickness:number('edge-thickness'), close_gaps:number('edge-close-gaps'),
    invert:$('edge-invert').checked, long_side:number('edge-long-side') || 0, fps:number('edge-fps') || 0,
    start:number('edge-start') || 0, end:end ? number('edge-end') : null};
}
function syncEdgeSource() {
  const item = media.source;
  const sourceKey = item?.id || '';
  if (sourceKey !== announcedTrackingSource) {
    announcedTrackingSource = sourceKey;
    window.dispatchEvent(new CustomEvent('vfx-tracking-source',{detail:{source:item || null}}));
  }
  $('edge-source-name').textContent = item ? `${item.name} · ${item.width} × ${item.height} · ${item.duration ? item.duration.toFixed(1)+' с' : ''}` : 'Нажмите здесь или перетащите видео.';
  const max = item ? Math.max(0, (item.frames || 1)-1) : 0;
  $('edge-frame').max = max;
  $('edge-frame').value = Math.min(Number($('edge-frame').value), max);
  $('edge-frame-value').textContent = $('edge-frame').value;
  $('edge-create').disabled = !item || !!edgeActive || edgeBusy;
  $('edge-preview').disabled = !item || edgePreviewBusy;
}
function showEdgeStudio(show=true) {
  if (show) syncEdgeSource();
  navigate(show ? 'edges' : 'studio');
}
function navigate(page) {
  window.dispatchEvent(new CustomEvent('vfx-navigate',{detail:{page}}));
}
function displayEdge(job) {
  if (!job) return;
  const running = ['queued','running'].includes(job.status);
  $('edge-progress').hidden = !running;
  $('edge-progress-bar').style.width = `${(job.progress || 0)*100}%`;
  $('edge-progress-label').textContent = running ? `Обработка кадров: ${job.done || 0}${job.total ? ' / '+job.total : ''}` : job.status === 'completed' ? 'Готово' : job.status === 'cancelled' ? 'Остановлено' : 'Ошибка';
  $('edge-create').disabled = running || !media.source;
  edgeActive = running ? job.id : null;
  if (!running) edgeBusy = false;
  if (job.status === 'completed' && job.asset) {
    media.edges = job.asset; renderMedia('edges');
    $('edge-ready').hidden = false;
    $('edge-use').onclick = () => { setMode('edges'); showEdgeStudio(false); document.querySelector('.materials').scrollIntoView({behavior:'smooth',block:'start'}); notify('Контуры подключены к основной генерации.'); };
    persist();
  }
  if (!running && job.status === 'failed') error('edge-error', job.error || 'Не удалось создать контуры.');
  syncEdgeSource();
}
async function refreshEdgeJob() {
  if (!edgeActive) return;
  try { displayEdge(await request(api+'/edge-jobs/'+edgeActive)); } catch (e) { error('edge-error', e.message); }
}
async function edgePreview() {
  if (!media.source || edgePreviewBusy) return;
  edgePreviewBusy = true; syncEdgeSource(); error('edge-error','');
  try {
    const result = await request(api+'/edge-preview', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(edgeSettings())});
    $('edge-source-preview').src = result.source; $('edge-source-preview').hidden = false;
    $('edge-result-preview').src = result.edges; $('edge-result-preview').hidden = false;
  } catch (e) { error('edge-error', e.message); }
  finally { edgePreviewBusy = false; syncEdgeSource(); }
}
async function upload(role, file) {
  if (!file) return;
  const card = document.querySelector(`[data-role="${role}"]`);
  if (card.getAttribute('aria-busy') === 'true') return;
  card.setAttribute('aria-busy', 'true');
  $('file-'+role).disabled = true;
  if (role === 'source') $('edge-file').disabled = true;
  card.querySelector('.remove').disabled = true;
  busyUploads++; action(); error('upload-error', '');
  document.querySelector(`[data-role="${role}"] .file-info`).textContent = 'Импорт…';
  try {
    const body = new FormData(); body.append('role', role); body.append('file', file);
    media[role] = await request(api+'/assets', {method: 'POST', body});
    renderMedia(role); syncFileSize(); syncEdgeSource(); error('form-error', '');
  } catch (e) { renderMedia(role); error('upload-error', e.message); }
  finally { card.removeAttribute('aria-busy'); $('file-'+role).disabled = false; $('file-'+role).value = ''; if (role === 'source') $('edge-file').disabled = false; card.querySelector('.remove').disabled = false; busyUploads--; action(); }
}
for (const role of roles) {
  const card = document.querySelector(`[data-role="${role}"]`);
  $('file-'+role).addEventListener('change', e => upload(role, e.target.files[0]));
  card.querySelector('.remove').onclick = () => { delete media[role]; renderMedia(role); syncFileSize(); syncEdgeSource(); error('form-error', ''); };
}
$('edge-pick').onclick = () => $('edge-file').click();
$('edge-file').onchange = e => upload('source', e.target.files[0]);
window.addEventListener('vfx-page-changed', event => {
  if (event.detail?.page === 'edges') syncEdgeSource();
  if (event.detail?.page === 'history') refreshHistory();
  if (event.detail?.page === 'engine' || event.detail?.page === 'settings') refreshEngine();
});
window.addEventListener('vfx-request-editor-source', () => {
  window.dispatchEvent(new CustomEvent('vfx-editor-input',{detail:media[mode === 'source' ? 'source' : mode] || null}));
});
window.addEventListener('vfx-use-edited', event => {
  media.source=event.detail; delete media.mask;
  renderMedia('source'); renderMedia('mask');
  $('auto-size').checked=true; $('match-source').checked=true;
  setMode('source'); showEdgeStudio(false); syncEdgeSource(); persist();
  document.querySelector('.materials').scrollIntoView({behavior:'smooth',block:'center'});
  notify('Видео подключено к генерации. Прежняя маска сброшена: при необходимости импортируйте маску для нового видео.');
});
$('edge-close').onclick = () => showEdgeStudio(false);
$('edge-frame').oninput = () => { $('edge-frame-value').textContent = $('edge-frame').value; edgePreview(); };
document.querySelectorAll('.edge-controls input,.edge-controls select,.edge-checks input').forEach(control => control.addEventListener('change', edgePreview));
$('edge-preview').onclick = edgePreview;
$('edge-create').onclick = async () => {
  if (!media.source || edgeBusy) return;
  edgeBusy = true; error('edge-error',''); syncEdgeSource(); $('edge-ready').hidden = true;
  try { const job = await request(api+'/edge-jobs', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(edgeSettings())}); edgeActive = job.id; displayEdge(job); }
  catch (e) { error('edge-error',e.message); edgeBusy = false; syncEdgeSource(); }
};
$('edge-cancel').onclick = async () => { if (edgeActive) await request(api+'/edge-jobs/'+edgeActive+'/cancel',{method:'POST'}).catch(e=>error('edge-error',e.message)); };
for (const field of fields) $(field).addEventListener('input', format);
$('black_generates').addEventListener('change', format);
if ($('cpu_offload')) {
  $('cpu_offload').checked = true;
  $('cpu_offload').addEventListener('change', () => {
    cpuOffloadPreferred = $('cpu_offload').checked;
    showCpuOffload();
    persist();
  });
}
$('auto-size').addEventListener('change', () => { error('form-error', ''); syncFileSize(); });
$('match-source').addEventListener('change', () => { syncTimeline(); format(); });
document.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => setMode(b.dataset.mode));
document.querySelectorAll('[data-size]').forEach(b => b.onclick = () => { const [w, h] = b.dataset.size.split(','); $('width').value = w; $('height').value = h; format(); });
$('example').onclick = () => { $('prompt').value = 'A cinematic wide shot of a forest at dawn, soft sunlight through mist, leaves gently moving in the wind, slow camera push forward, natural colors, detailed textures'; format(); };
$('save-project').onclick = () => {
  const blob = new Blob([JSON.stringify(project(), null, 2)], {type: 'application/json'}), link = document.createElement('a');
  link.href = URL.createObjectURL(blob); link.download = 'vfx-studio-ai-project.json'; link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  notify('Проект сохранён. Файлы материалов остаются в хранилище этого движка.');
};
async function restore(saved) {
  if (!saved || saved.version !== 2 || !saved.settings) throw new Error('Неподдерживаемый формат проекта');
  const selectionBeforeRestore = trackingSelectionRevision;
  busyUploads++; action();
  try {
  for (const key of fields) if (key !== 'dtype' && saved.settings[key] != null) $(key).value = saved.settings[key];
  if (saved.settings.options?.dtype) $('dtype').value = saved.settings.options.dtype;
  cpuOffloadPreferred = typeof saved.settings.options?.cpu_offload === 'boolean' ? saved.settings.options.cpu_offload : true;
  showCpuOffload();
  $('black_generates').checked = saved.settings.black_generates ?? true;
  $('auto-size').checked = saved.auto_size ?? true;
  $('match-source').checked = saved.settings.match_source ?? true;
  selected = saved.settings.backend || selected;
  media = {};
  let missing = 0;
  await Promise.all(roles.map(async role => {
    const ident = saved.media?.[role]?.id;
    if (!ident || !/^[a-f0-9]{32}$/.test(ident)) return;
    try {
      const item = await request(`${api}/assets/${ident}/metadata`);
      if (item.role !== role) throw new Error('Role mismatch');
      media[role] = item;
    } catch { missing++; }
  }));
  let restoredTracking = null;
  const savedTrackingId = saved.tracking?.id;
  if (savedTrackingId && /^[a-f0-9]{32}$/.test(savedTrackingId)) {
    try {
      const item = await request(`${api}/assets/${savedTrackingId}/metadata`);
      if (item.role !== 'tracking') throw new Error('Role mismatch');
      restoredTracking = item;
    } catch { missing++; }
  }
  if (trackingSelectionRevision === selectionBeforeRestore) trackingAsset = restoredTracking;
  window.dispatchEvent(new CustomEvent('vfx-tracking-input',{detail:{asset:trackingAsset,source:media.source || null}}));
  roles.forEach(renderMedia);
  syncEdgeSource();
  setMode(['source', 'depth', 'edges'].includes(saved.mode) ? saved.mode : 'source');
  await refreshEngine(); format();
  if (missing) notify('Некоторые материалы недоступны. Импортируйте их заново.');
  } finally { busyUploads--; action(); }
}
function flushBlenderImport() {
  if (!clientReady || !pendingBlender.size || active || busyUploads || submitting || resuming) return;
  // Apply a replaced source before its new mask. Keep every other role when
  // several Blender exports arrive during a long-running generation.
  const batch = [...pendingBlender.values()].sort((a,b) =>
    (b.asset.role === 'source') - (a.asset.role === 'source') || a.sequence - b.sequence);
  pendingBlender.clear();
  const applied = batch.filter(detail => applyBlenderAsset(detail));
  const latestPrompt = applied.filter(detail => detail.prompt && detail.asset.role !== 'tracking').sort((a,b) => a.sequence-b.sequence).at(-1)?.prompt;
  if (latestPrompt) { $('prompt').value = latestPrompt.slice(0,10000); format(); }
}
function applyBlenderAsset({asset:item, prompt, manual}) {
  const key = item.id + ':' + (prompt || '');
  if (!manual && key === lastBlenderAssets.get(item.role)) return false;
  lastBlenderAssets.set(item.role, key);
  if (item.role === 'tracking') {
    trackingAsset = item;
    window.dispatchEvent(new CustomEvent('vfx-tracking-input',{detail:{asset:item,source:media.source || null}}));
    persist(); notify(`Точки трекинга «${item.name}» подключены для просмотра.`);
    if (manual) navigate('tracking');
    return true;
  }
  if (item.role === 'source' && media.source?.id !== item.id) {
    delete media.mask; renderMedia('mask');
    $('auto-size').checked = $('match-source').checked = true;
  }
  media[item.role] = item; renderMedia(item.role);
  if (['source','mask'].includes(item.role)) setMode('source');
  else if (['depth','edges'].includes(item.role)) setMode(item.role);
  syncFileSize(); syncEdgeSource(); persist();
  notify(`Материал «${item.name}» подключён из Blender.`);
  if (manual) navigate('studio');
  return true;
}
function receiveBlenderAsset(detail) {
  const item = detail?.asset;
  if (!item || !/^[a-f0-9]{32}$/.test(item.id) || !(roles.includes(item.role) || item.role === 'tracking')) return;
  pendingBlender.set(item.role, {asset:item, prompt:typeof detail.prompt === 'string' ? detail.prompt : '', manual:!!detail.manual, sequence:++blenderSequence});
  if (active || busyUploads || submitting || resuming) notify('Материал из Blender получен. Подключим его после текущей операции.');
  flushBlenderImport();
}
window.addEventListener('vfx-blender-asset', event => receiveBlenderAsset(event.detail));
window.addEventListener('vfx-tracking-selected', event => {
  const item = event.detail?.asset;
  if (item === null || (item?.role === 'tracking' && /^[a-f0-9]{32}$/.test(item.id))) {
    trackingSelectionRevision++;
    trackingAsset = item; persist();
  }
});
window.addEventListener('vfx-request-tracking-source', () => {
  window.dispatchEvent(new CustomEvent('vfx-tracking-input',{detail:{asset:trackingAsset,source:media.source || null}}));
});
async function importLinkedAsset() {
  const params = new URLSearchParams(location.search);
  const ident = params.get('asset');
  if (!ident || !/^[a-f0-9]{32}$/.test(ident)) return;
  try {
    const item = await request(`${api}/assets/${ident}/metadata`);
    if (!(roles.includes(item.role) || item.role === 'tracking')) throw new Error('Этот тип материала нельзя автоматически подключить к студии.');
    receiveBlenderAsset({asset:item, prompt:params.get('prompt') || ''});
    history.replaceState(null, '', location.pathname + (location.hash || ''));
  } catch (e) { notify(`Не удалось подключить материал из Blender: ${e.message}`); }
}
$('open-project').onclick = () => $('project-file').click();
$('project-file').onchange = async e => {
  try {
    if (active || busyUploads || submitting || resuming) throw new Error('Дождитесь завершения текущей операции.');
    const file = e.target.files[0]; if (!file) return;
    if (file.size > 1024*1024) throw new Error('Слишком большой файл проекта');
    await restore(JSON.parse(await file.text()));
  } catch (error) { notify(error.message); }
  finally { e.target.value = ''; }
};
function showBackend() {
  engine = backends.find(b => b.id === selected) || null;
  if (!engine) { showCpuOffload(); action(); return; }
  $('backend').value = selected;
  $('engine-name').textContent = engine.name;
  $('download-percent').textContent = engine.files_ready ? '100%' : '—';
  $('model-progress').style.width = engine.files_ready ? '100%' : '0';
  $('download-size').textContent = `Выбранные веса: ${(engine.model_bytes/1e9).toFixed(1)} ГБ`;
  $('runtime-state').textContent = 'Python: '+(engine.runtime_ready ? 'найден' : 'не найден');
  $('validation-state').textContent = 'Генерация: '+(engine.successful_run ? 'есть успешный запуск' : 'не проверена');
  $('model-path').textContent = engine.model_path || '';
  $('engine-stage').textContent = engine.ready ? 'Файлы модели готовы к проверке' : 'Требуется настройка';
  $('engine-detail').textContent = engine.ready ? 'Наличие весов и Python проверено. Требования к GPU проверяются перед загрузкой; полный рендер и качество выбранной модели требуют проверки.' : 'Отсутствует: '+(engine.missing || []).join(', ');
  if (engine.setup?.phase === 'failed') $('engine-detail').textContent = engine.setup.error;
  else if (engine.setup?.phase === 'installing_runtime') $('engine-stage').textContent = 'Устанавливается вычислительная среда';
  else if (engine.setup?.phase === 'downloading_models') $('engine-stage').textContent = 'Проверка места и загрузка весов';
  $('engine-pill').classList.toggle('ready', engine.ready);
  $('engine-pill').querySelector('span').textContent = engine.ready ? 'Файлы модели готовы' : 'Настройка движка';
  $('control-note').textContent = engine.source_with_controls ? 'Исходник и маска используются вместе с выбранной глубиной или контурами.' : 'Выберите исходник с маской, глубину или контуры. Эта модель принимает один управляющий видеопоток.';
  document.querySelectorAll('[data-mode]').forEach(b => b.disabled = b.dataset.mode === 'source' ? !engine.source : !engine.controls.includes(b.dataset.mode));
  if (mode !== 'source' && !engine.controls.includes(mode)) setMode('source');
  const precisions = engine.options?.dtype || [];
  if (JSON.stringify([...$('dtype').options].map(o => o.value)) !== JSON.stringify(precisions)) {
    const previous = $('dtype').value; $('dtype').replaceChildren(...precisions.map(p => new Option(p.toUpperCase(), p)));
    if (precisions.includes(previous)) $('dtype').value = previous;
  }
  $('dtype').disabled = !precisions.length;
  if (engine.fixed_fps) {
    $('fps').value=engine.fixed_fps; $('guidance').value=1; $('negative_prompt').value='';
    if (!$('steps').dataset.backend && Number($('steps').value)===30) {
      $('steps').value=50; $('steps-value').textContent='50';
    }
  }
  $('steps').dataset.backend=engine.id;
  $('guidance').disabled=!!engine.fixed_fps; $('negative_prompt').disabled=!!engine.fixed_fps;
  showCpuOffload();
  setMode(mode);
  syncFileSize();
  if (engine.fixed_fps) $('fps').disabled=true;
}
$('backend').onchange = () => { selected = $('backend').value; showBackend(); persist(); };
async function refreshEngine() {
  try {
    backends = await request(api+'/backends');
    if (!backends.some(b => b.id === selected)) selected = (backends.find(b => b.default) || backends[0])?.id || '';
    const select = $('backend');
    if (JSON.stringify([...select.options].map(o => o.value)) !== JSON.stringify(backends.map(b => b.id))) select.replaceChildren(...backends.map(b => new Option(b.name, b.id)));
    showBackend();
  } catch { engine = null; showCpuOffload(); $('engine-stage').textContent = 'Нет связи с движком'; action(); }
}
function canResume(job) {
  return !!job && ['failed', 'cancelled'].includes(job.status) && job.can_resume === true;
}
function resumeCount(job, key) {
  const value = Number(job[key]);
  return Number.isFinite(value) ? Math.max(0, Math.floor(value)) : 0;
}
function resumeLabel(job) {
  return job.resume_kind !== 'restart' && ['saved_frames', 'saved_chunks', 'saved_steps'].some(key => resumeCount(job, key) > 0)
    ? 'Продолжить генерацию' : 'Повторить с начала';
}
function resumeHint(job) {
  if (!canResume(job)) return job.resume_error ? `Продолжение недоступно: ${job.resume_error}` : '';
  const frames = resumeCount(job, 'saved_frames'), chunks = resumeCount(job, 'saved_chunks'), total = resumeCount(job, 'total_chunks');
  const saved = `Сохранено: ${frames} кадров · ${chunks}${total ? ' / '+total : ''} частей`;
  const progress = job.resume_kind === 'restart' ? 'Сохранённого прогресса нет. Генерация начнётся с начала.'
    : job.resume_kind === 'steps' ? `${saved} · ${resumeCount(job, 'saved_steps')} шагов. Продолжим с сохранённого шага.`
    : `${saved}. Незавершённая часть будет рассчитана заново.`;
  return progress+' Используем прежние seed, параметры и материалы.';
}
function displayJob(job) {
  window.dispatchEvent(new CustomEvent('vfx-job-status', {detail: job}));
  displayedJob = job; jobDisplayRevision++;
  $('edit-generated').hidden = job.status !== 'completed';
  $('edit-generated').onclick = () => window.dispatchEvent(new CustomEvent('vfx-editor-input',{detail:{generation:job.id}}));
  const message = job.error?.startsWith('Traceback') ? job.error.trim().split('\n').at(-1).replace(/^\w*Error: /, '') : job.error;
  error('job-error', message);
  const running = ['queued', 'running'].includes(job.status);
  $('resume-generation').hidden = !canResume(job);
  $('resume-generation').textContent = resumeLabel(job);
  const hint = ['failed', 'cancelled'].includes(job.status) ? resumeHint(job) : '';
  $('resume-hint').textContent = hint; $('resume-hint').hidden = !hint;
  $('job-overlay').hidden = !running; $('job-stage').textContent = job.stage;
  $('job-progress').style.width = (job.progress == null ? 0 : job.progress*100)+'%';
  $('result-status').textContent = job.stage;
  if (job.status === 'completed') {
    $('viewer-empty').hidden = true; $('output').hidden = false;
    if ($('output').getAttribute('src') !== job.result_url) $('output').src = job.result_url;
    $('download').href = job.result_url; $('download').hidden = false;
  } else {
    $('output').pause(); $('output').removeAttribute('src'); $('output').load();
    $('output').hidden = true; $('download').hidden = true; $('viewer-empty').hidden = running;
  }
  if (!running) active = null;
  action();
}
async function pollJob() {
  if (!active) return;
  const ident = active;
  try {
    const job = await request(api+'/jobs/'+ident);
    if (active !== ident) return;
    displayJob(job);
    if (!active) { refreshHistory(); refreshEngine(); }
  } catch (e) { error('job-error', e.message); }
}
$('generate').onclick = async () => {
  if (submitting || resuming || active || busyUploads) return;
  error('form-error', '');
  if (!$('prompt').value.trim()) { error('form-error', 'Опишите желаемую сцену.'); $('prompt').focus(); return; }
  syncFileSize();
  if (sizeProblem) { error('form-error', sizeProblem); return; }
  submitting = true; action();
  try {
    const job = await request(api+'/jobs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(settings())});
    active = job.id; displayJob(job); refreshHistory();
  } catch (e) { error('form-error', e.message); }
  finally { submitting = false; action(); }
};
$('cancel').onclick = async () => {
  if (!active) return;
  try { await request(api+'/jobs/'+active+'/cancel', {method: 'POST'}); $('job-stage').textContent = 'Останавливаем…'; }
  catch (e) { error('job-error', e.message); }
};
async function resumeJob(job) {
  if (!canResume(job) || active || busyUploads || submitting || resuming) return;
  resuming = job.id;
  navigate('studio'); displayJob(job);
  $('viewer').scrollIntoView({behavior: 'smooth', block: 'center'});
  try {
    const resumed = await request(`${api}/jobs/${encodeURIComponent(job.id)}/resume`, {method: 'POST'});
    active = resumed.id; displayJob(resumed); refreshHistory();
  } catch (e) { error('job-error', e.message); }
  finally { resuming = null; action(); }
}
$('resume-generation').onclick = () => resumeJob(displayedJob);
async function refreshHistory() {
  try {
    const jobs = await request(api+'/jobs'), list = $('history-list');
    list.replaceChildren(); historyResumeButtons = []; list.className = jobs.length ? '' : 'history-empty';
    if (!jobs.length) { list.textContent = 'Ваши генерации появятся здесь.'; return; }
    for (const job of jobs) {
      const entry = document.createElement('div'); entry.className = 'history-entry';
      const button = document.createElement('button'); button.className = 'history-item';
      button.type = 'button'; button.setAttribute('aria-label', `Открыть задачу: ${job.prompt || job.id}`);
      const dot = document.createElement('span'); dot.className = 'dot';
      const body = document.createElement('span'), title = document.createElement('strong'), desc = document.createElement('small'), time = document.createElement('span');
      title.textContent = job.prompt; desc.textContent = job.stage;
      time.textContent = new Date(job.created*1000).toLocaleTimeString('ru-RU', {hour: '2-digit', minute: '2-digit'});
      body.append(title, desc);
      if (['failed', 'cancelled'].includes(job.status)) {
        const hint = resumeHint(job);
        if (hint) { const note = document.createElement('small'); note.className = 'history-resume-note'; note.textContent = hint; body.append(note); }
      }
      button.append(dot, body, time);
      button.onclick = async () => {
        if (submitting || resuming || busyUploads) { notify('Дождитесь текущей операции.'); return; }
        if (active && active !== job.id) { notify('Дождитесь текущей задачи.'); return; }
        try {
          const revision = jobDisplayRevision;
          const current = await request(api+'/jobs/'+job.id);
          if (revision !== jobDisplayRevision || submitting || resuming || busyUploads || (active && active !== current.id)) return;
          if (['queued', 'running'].includes(current.status)) active = current.id;
          navigate('studio'); displayJob(current); $('viewer').scrollIntoView({behavior: 'smooth', block: 'center'});
        } catch (e) { error('job-error', e.message); }
      };
      // The row's empty background also opens the job; child buttons keep their own actions.
      entry.onclick = event => { if (!event || event.target === entry) return button.onclick(); };
      entry.append(button);
      if (canResume(job)) {
        const resume = document.createElement('button'); resume.type = 'button'; resume.className = 'quiet history-resume';
        resume.textContent = resumeLabel(job); resume.title = resumeHint(job);
        resume.setAttribute('aria-label', `${resumeLabel(job)}: ${job.prompt || job.id}`);
        resume.onclick = () => resumeJob(job); historyResumeButtons.push(resume); entry.append(resume);
      }
      list.append(entry);
    }
    const running = jobs.find(j => ['queued', 'running'].includes(j.status));
    if (running && !active && !resuming && !submitting) { active = running.id; displayJob(running); }
    action();
  } catch {}
}
$('refresh-history').onclick = refreshHistory;
(async () => {
  const saved = localStorage.getItem('vfx-project');
  try { if (saved) await restore(JSON.parse(saved)); } catch {}
  setMode(mode); format(); await refreshEngine(); await refreshHistory();
  clientReady = true; flushBlenderImport();
  window.dispatchEvent(new CustomEvent('vfx-tracking-input',{detail:{asset:trackingAsset,source:media.source || null}}));
  await importLinkedAsset();
  syncEdgeSource();
  setInterval(refreshEngine, 5000); setInterval(pollJob, 1500);
  setInterval(refreshEdgeJob, 1000);
})();
})();
