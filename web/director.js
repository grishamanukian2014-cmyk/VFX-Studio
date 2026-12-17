(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const clone = value => JSON.parse(JSON.stringify(value));
  const uid = () => crypto.randomUUID().replaceAll('-', '');
  const draftKey = 'vfx-studio-director-draft-v1';
  const constraintKinds = { depth: 'Глубина', edges: 'Контуры', source: 'Исходник', shape: 'Форма', camera: 'Камера', appearance: 'Внешность' };
  const materialControls = { source: 'material-source', mask: 'material-mask', depth: 'material-depth', edges: 'material-edges', end_frame: 'material-end-frame' };
  const settingsControls = { steps: 'setting-steps', guidance: 'setting-guidance', seed: 'setting-seed', width: 'setting-width', height: 'setting-height', frames: 'setting-frames', fps: 'setting-fps' };
  let doc, projectId = null, revisionId = null, selectedShot = null;
  let dirty = true, edit = 0, busy = 0, plan = null, materials = [], status = null;
  let entityRaw = {}, shotRaw = {}, jobId = null, polling = null, modelChoice = '';

  function node(tag, text, className) {
    const value = document.createElement(tag);
    if (text !== undefined) value.textContent = text;
    if (className) value.className = className;
    return value;
  }
  function notice(message, type = '') {
    $('notice').textContent = message;
    $('notice').className = 'notice' + (type ? ' ' + type : '');
  }
  function failure(error) { notice(error.message || String(error), 'error'); }
  async function api(path, options = {}) {
    const response = await fetch('/api/v1' + path, {
      ...options, headers: { ...(options.body && !(options.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {}), ...options.headers }
    });
    const type = response.headers.get('content-type') || '';
    const data = type.includes('application/json') ? await response.json() : await response.text();
    if (!response.ok) {
      const detail = data && data.detail;
      const error = new Error(typeof detail === 'string' ? detail : typeof data === 'string' ? data : JSON.stringify(detail || data));
      error.status = response.status;
      throw error;
    }
    return data;
  }
  const post = (path, data) => api(path, { method: 'POST', body: JSON.stringify(data) });
  function currentShot() { return doc.shots.find(shot => shot.id === selectedShot); }
  function parseJson(value, label) {
    try { return JSON.parse(value); }
    catch { throw new Error(label + ': исправьте JSON перед сохранением.'); }
  }
  function readDocument() {
    captureShot();
    const result = clone(doc);
    result.title = $('project-title').value;
    result.script = $('project-script').value;
    result.world_description = $('project-world').value;
    result.style = $('project-style').value;
    result.facts = parseJson($('facts-json').value, 'Факты мира');
    result.scene = parseJson($('scene-json').value, '3D-сцена');
    for (const entity of result.entities) {
      if (entityRaw[entity.id]) entity.properties = parseJson(entityRaw[entity.id], 'Свойства ' + entity.name);
    }
    for (const shot of result.shots) {
      if (shotRaw[shot.id]) shot.constraints = parseJson(shotRaw[shot.id], 'Ограничения плана ' + shot.title);
    }
    return result;
  }
  function rawDraft() {
    captureShot();
    const document = clone(doc);
    document.title = $('project-title').value;
    document.script = $('project-script').value;
    document.world_description = $('project-world').value;
    document.style = $('project-style').value;
    return { version: 1, document, projectId, revisionId, selectedShot, dirty, entityRaw, shotRaw,
      facts: $('facts-json').value, scene: $('scene-json').value, planner: $('planner').value,
      model: $('planner-model').value || modelChoice, settings: settingsDraft(), jobId };
  }
  function persist() {
    try { localStorage.setItem(draftKey, JSON.stringify(rawDraft())); }
    catch { notice('Черновик пока хранится в окне: браузер не смог сохранить его локально. Сохраните версию на движке.', 'error'); }
  }
  function changed() {
    dirty = true; edit += 1; plan = null;
    $('plan-output').hidden = true;
    syncButtons(); persist();
  }
  function syncButtons() {
    $('save-project').disabled = busy > 0;
    $('new-project').disabled = $('reload-project').disabled = busy > 0;
    for (const button of document.querySelectorAll('#project-list button, #revision-list button')) button.disabled = busy > 0;
    $('prepare-plan').disabled = busy > 0 || !doc.shots.length;
    $('run-plan').disabled = busy > 0 || dirty || !plan || !!status?.release_required;
    $('release-planner').disabled = busy > 0;
    $('remove-shot').disabled = busy > 0 || !currentShot();
    $('shot-editor').disabled = !currentShot();
    $('revision-label').textContent = revisionId ? `Версия ${revisionId.slice(0, 8)}${dirty ? ' · есть правки' : ''}` : 'Несохранённый проект';
  }
  async function operation(action) {
    busy += 1; syncButtons();
    try { return await action(); }
    catch (error) { failure(error); throw error; }
    finally { busy -= 1; syncButtons(); }
  }
  function guarded(action) { return () => { Promise.resolve().then(action).catch(failure); }; }
  function fillOptions(select, entries, selected, multiple = false) {
    const previous = Array.isArray(selected) ? selected : [selected];
    select.replaceChildren();
    if (!multiple) {
      const empty = node('option', 'Не выбрано'); empty.value = ''; select.append(empty);
    }
    for (const item of entries) {
      const option = node('option', item.label); option.value = item.id;
      option.selected = previous.includes(item.id); select.append(option);
    }
    for (const id of previous.filter(value => value && !entries.some(entry => entry.id === value))) {
      const option = node('option', 'Материал недоступен · ' + id.slice(0, 8)); option.value = id;
      option.selected = true; select.append(option);
    }
    if (!multiple && !selected) select.value = '';
  }
  function renderEntityChoices() {
    const target = $('shot-entities'), shot = currentShot(); target.replaceChildren();
    if (!doc.entities.length) target.append(node('p', 'Добавьте персонажей или объекты мира.', 'muted'));
    for (const entity of doc.entities) {
      const label = node('label'), input = node('input'); input.type = 'checkbox'; input.value = entity.id;
      input.checked = !!shot && shot.entity_ids.includes(entity.id);
      input.addEventListener('change', () => { captureShot(); changed(); });
      label.append(input, document.createTextNode(entity.name || 'Без имени')); target.append(label);
    }
  }
  function renderEntities() {
    $('entity-list').replaceChildren();
    if (!doc.entities.length) $('entity-list').append(node('p', 'Пока нет участников мира.', 'muted'));
    for (const entity of doc.entities) {
      const card = node('div', undefined, 'entity-card'), heading = node('div', undefined, 'entity-heading');
      const name = node('input'); name.value = entity.name; name.maxLength = 256; name.placeholder = 'Имя'; name.setAttribute('aria-label', 'Имя участника');
      name.addEventListener('input', () => { entity.name = name.value; captureShot(); renderEntityChoices(); changed(); });
      const kind = node('select'); kind.setAttribute('aria-label', 'Тип участника');
      for (const [value, title] of Object.entries({ character: 'Персонаж', object: 'Объект', location: 'Место' })) {
        const option = node('option', title); option.value = value; kind.append(option);
      }
      kind.value = entity.kind;
      kind.addEventListener('change', () => { entity.kind = kind.value; changed(); });
      const remove = node('button', 'Убрать', 'quiet'); remove.type = 'button';
      remove.addEventListener('click', guarded(() => {
        const snapshot = readDocument(), facts = snapshot.facts;
        if (!Array.isArray(facts)) throw new Error('Факты должны быть JSON-массивом.');
        doc = snapshot;
        doc.entities = doc.entities.filter(value => value.id !== entity.id);
        for (const shot of doc.shots) {
          shot.entity_ids = shot.entity_ids.filter(id => id !== entity.id);
          const constraints = parseJson(shotRaw[shot.id] || JSON.stringify(shot.constraints), 'Ограничения');
          shot.constraints = constraints.filter(value => value.target_id !== entity.id);
          shotRaw[shot.id] = JSON.stringify(shot.constraints, null, 2);
        }
        $('facts-json').value = JSON.stringify(facts.filter(value => value.entity_id !== entity.id), null, 2);
        if (doc.scene) {
          for (const record of [...(Array.isArray(doc.scene.objects) ? doc.scene.objects : []), ...(Array.isArray(doc.scene.cameras) ? doc.scene.cameras : [])]) {
            if (record.entity_id === entity.id) record.entity_id = null;
          }
          $('scene-json').value = JSON.stringify(doc.scene, null, 2);
        }
        delete entityRaw[entity.id]; renderEntities(); renderShot(); changed();
      }));
      heading.append(name, kind, remove);
      const description = node('textarea'); description.rows = 3; description.maxLength = 32000;
      description.placeholder = 'Внешность, форма, одежда и важные детали'; description.value = entity.description || '';
      description.setAttribute('aria-label', 'Описание участника');
      description.addEventListener('input', () => { entity.description = description.value; changed(); });
      const details = node('details'), summary = node('summary', 'Свойства и референсы'); details.append(summary);
      const properties = node('textarea'); properties.rows = 4; properties.className = 'code';
      properties.setAttribute('aria-label', 'Свойства участника в JSON');
      properties.value = entityRaw[entity.id] || JSON.stringify(entity.properties || {}, null, 2);
      properties.addEventListener('input', () => { entityRaw[entity.id] = properties.value; changed(); });
      const references = node('select'); references.multiple = true; references.size = 3; references.setAttribute('aria-label', 'Референсы участника');
      fillOptions(references, materials.filter(value => value.role === 'reference').map(value => ({ id: value.id, label: value.name })), entity.reference_ids || [], true);
      references.addEventListener('change', () => { entity.reference_ids = Array.from(references.selectedOptions, option => option.value); changed(); });
      details.append(node('p', 'Стабильный ID: ' + entity.id, 'entity-id'), properties, references);
      card.append(heading, description, details); $('entity-list').append(card);
    }
    renderEntityChoices();
  }
  function renderConstraints() {
    const shot = currentShot(); $('constraint-list').replaceChildren();
    if (!shot) return;
    for (const [kind, title] of Object.entries(constraintKinds)) {
      const label = node('label', title), select = node('select');
      for (const [value, text] of [['', 'Не задано'], ['off', 'Отключено'], ['preferred', 'Предпочтительно'], ['required', 'Обязательно']]) {
        const option = node('option', text); option.value = value; select.append(option);
      }
      const global = shot.constraints.find(value => value.kind === kind && !value.target_id);
      select.value = global ? global.mode : '';
      select.addEventListener('change', guarded(() => {
        const constraints = parseJson($('constraints-json').value, 'Ограничения');
        if (!Array.isArray(constraints)) throw new Error('Ограничения должны быть массивом.');
        const previous = constraints.find(value => value.kind === kind && !value.target_id);
        shot.constraints = constraints.filter(value => value.kind !== kind || value.target_id);
        if (select.value) shot.constraints.push({ ...(previous || { id: uid(), kind, target_id: null, description: '' }), mode: select.value });
        shotRaw[shot.id] = JSON.stringify(shot.constraints, null, 2);
        $('constraints-json').value = shotRaw[shot.id]; changed();
      }));
      label.append(select); $('constraint-list').append(label);
    }
  }
  function renderShotPicker() {
    $('shot-picker').replaceChildren();
    for (const shot of doc.shots) {
      const option = node('option', shot.title || 'Без названия'); option.value = shot.id; $('shot-picker').append(option);
    }
    if (!doc.shots.some(shot => shot.id === selectedShot)) selectedShot = doc.shots[0]?.id || null;
    $('shot-picker').value = selectedShot || '';
  }
  function renderShot() {
    const shot = currentShot();
    $('shot-title').value = shot?.title || ''; $('shot-time').value = shot?.story_time ?? 0;
    $('shot-brief').value = shot?.brief || ''; $('conditioning').value = shot?.conditioning || 'none';
    $('constraints-json').value = shot ? shotRaw[shot.id] || JSON.stringify(shot.constraints || [], null, 2) : '[]';
    const inputs = shot?.inputs || {};
    for (const [role, id] of Object.entries(materialControls)) {
      const selected = ['depth', 'edges'].includes(role) ? inputs.controls?.[role] : inputs[role];
      fillOptions($(id), materials.filter(value => value.role === role).map(value => ({ id: value.id, label: value.name })), selected);
    }
    fillOptions($('material-references'), materials.filter(value => value.role === 'reference').map(value => ({ id: value.id, label: value.name })), inputs.references || [], true);
    let scene = doc.scene;
    try { scene = JSON.parse($('scene-json').value); } catch { /* Preserve invalid draft without inventing cameras. */ }
    fillOptions($('shot-camera'), (Array.isArray(scene?.cameras) ? scene.cameras : []).filter(value => value && typeof value.id === 'string').map(value => ({ id: value.id, label: value.name || value.id.slice(0, 8) })), shot?.camera_id);
    $('shot-frame').value = shot?.scene_frame ?? '';
    $('scene-summary').textContent = scene ? `${scene.objects?.length || 0} объектов · ${scene.cameras?.length || 0} камер · ${scene.contours?.length || 0} привязанных линий` : '3D-сцена не импортирована.';
    renderEntityChoices(); renderConstraints(); syncButtons();
  }
  function captureShot() {
    const shot = currentShot(); if (!shot) return;
    shot.title = $('shot-title').value; shot.story_time = Number($('shot-time').value);
    shot.brief = $('shot-brief').value; shot.conditioning = $('conditioning').value;
    shot.entity_ids = Array.from($('shot-entities').querySelectorAll('input:checked'), input => input.value);
    shot.inputs = { ...(shot.inputs || {}), source: $('material-source').value || null, mask: $('material-mask').value || null,
      end_frame: $('material-end-frame').value || null, references: Array.from($('material-references').selectedOptions, option => option.value),
      controls: { ...(shot.inputs?.controls || {}) } };
    for (const kind of ['depth', 'edges']) {
      const value = $('material-' + kind).value;
      if (value) shot.inputs.controls[kind] = value; else delete shot.inputs.controls[kind];
    }
    shot.camera_id = $('shot-camera').value || null;
    shot.scene_frame = $('shot-frame').value === '' ? null : Number($('shot-frame').value);
    shotRaw[shot.id] = $('constraints-json').value;
  }
  function renderDocument() {
    $('project-title').value = doc.title || ''; $('project-script').value = doc.script || '';
    $('project-world').value = doc.world_description || ''; $('project-style').value = doc.style || '';
    $('facts-json').value = JSON.stringify(doc.facts || [], null, 2);
    $('scene-json').value = JSON.stringify(doc.scene || null, null, 2);
    renderShotPicker(); renderEntities(); renderShot();
  }
  function emptyShot(number) {
    return { id: uid(), title: 'План ' + number, story_time: number - 1, brief: '', entity_ids: [], inputs: { controls: {}, references: [] }, constraints: [], conditioning: 'none', camera_id: null, scene_frame: null };
  }
  function newProject() {
    doc = { version: 1, title: 'Новый проект', script: '', world_description: '', style: '', entities: [], facts: [], shots: [emptyShot(1)], scene: null };
    projectId = revisionId = selectedShot = null; entityRaw = {}; shotRaw = {}; dirty = true; plan = null;
    edit += 1; renderDocument(); $('plan-output').hidden = true; persist();
    notice('Новый авторский проект. Сценарий сохранится целиком; для каждого плана задайте действие.');
  }
  function applyRevision(revision) {
    doc = clone(revision.document); projectId = revision.project_id; revisionId = revision.id;
    selectedShot = doc.shots[0]?.id || null; entityRaw = {}; shotRaw = {}; plan = null; dirty = false;
    edit += 1; renderDocument(); $('plan-output').hidden = true; persist();
  }
  async function refreshProjects() {
    const projects = await api('/projects'); $('project-list').replaceChildren();
    if (!projects.length) $('project-list').append(node('p', 'Сохранённых проектов пока нет.', 'muted'));
    for (const project of projects) {
      const button = node('button', project.title || 'Без названия'); button.type = 'button';
      button.disabled = busy > 0;
      button.classList.toggle('selected', project.id === projectId);
      button.addEventListener('click', guarded(() => operation(async () => {
        persist(); const result = await api('/projects/' + project.id); applyRevision(result.revision);
        await refreshRevisions(); await refreshProjects(); notice('Открыта сохранённая версия проекта.', 'success');
      })));
      $('project-list').append(button);
    }
  }
  async function refreshRevisions() {
    $('revision-list').replaceChildren();
    if (!projectId) { $('revision-list').append(node('p', 'Появятся после сохранения.', 'muted')); return; }
    const owner = projectId, revisions = await api('/projects/' + projectId + '/revisions');
    if (owner !== projectId) return;
    for (const revision of revisions) {
      const button = node('button', `Версия ${revision.sequence} · ${new Date(revision.created * 1000).toLocaleString('ru-RU')}`);
      button.type = 'button'; button.disabled = busy > 0; button.classList.toggle('selected', revision.id === revisionId);
      button.addEventListener('click', guarded(() => operation(async () => {
        const value = await api('/projects/' + owner + '/revisions/' + revision.id); applyRevision(value);
        await refreshRevisions(); notice('Открыта версия ' + revision.sequence + '. Новое сохранение требует актуальной родительской версии.');
      })));
      $('revision-list').append(button);
    }
  }
  async function saveProject() {
    const document = readDocument(), ticket = edit;
    if (!document.title.trim()) throw new Error('Укажите название проекта.');
    const revision = projectId ? await post('/projects/' + projectId + '/revisions', { parent_revision: revisionId, document }) : await post('/projects', { document });
    if (ticket === edit) {
      const shot = selectedShot; applyRevision(revision);
      if (doc.shots.some(value => value.id === shot)) { selectedShot = shot; renderShotPicker(); renderShot(); }
    } else { projectId = revision.project_id; revisionId = revision.id; dirty = true; }
    persist(); await refreshProjects(); await refreshRevisions(); syncButtons();
    notice(dirty ? 'Версия сохранена. Более новые правки в окне ещё не сохранены.' : 'Сценарий и мир сохранены новой версией.', 'success');
    return revision;
  }
  function settingsDraft() {
    const result = {};
    for (const [key, id] of Object.entries(settingsControls)) result[key] = $(id).value;
    result.match_source = $('setting-match-source').checked; return result;
  }
  function readSettings() {
    const result = {};
    for (const [key, id] of Object.entries(settingsControls)) {
      if (!$(id).checkValidity() || $(id).value === '') throw new Error('Проверьте параметр генерации: ' + $(id).parentElement.firstChild.textContent);
      result[key] = Number($(id).value);
    }
    result.match_source = $('setting-match-source').checked; return result;
  }
  function plannerHelp() {
    const ai = $('planner').value === 'ollama'; $('planner-model').disabled = !ai;
    $('planner-help').textContent = ai ? 'Ollama подготавливает промпт и выбирает нужные условия. При необходимости выполняет Canny, монтаж FFmpeg или экспорт контуров из вашей 3D-сцены. Мир сохраняется; видео запускается отдельной кнопкой.' : 'Ручной режим собирает явно заданные сведения и не интерпретирует сценарий как нейросеть.';
  }
  async function refreshPlanner() {
    status = await api('/director/status');
    const chosen = $('planner-model').value || modelChoice || status.model || '';
    fillOptions($('planner-model'), (status.models || []).map(value => ({ id: value.name, label: value.name })), '');
    if ((status.models || []).some(value => value.name === chosen)) $('planner-model').value = chosen;
    modelChoice = $('planner-model').value;
    $('planner-status').textContent = status.release_required ? 'Ollama ожидает выгрузки' : status.busy ? 'AI занят' : status.service_available || status.available ? 'Ollama подключён' : 'Ollama недоступен';
    $('planner-status').title = status.error || '';
    $('release-planner').hidden = !status.release_required;
    if (status.release_required) $('planner-help').textContent = status.error || 'Нужно завершить выгрузку модели Ollama перед видеогенерацией. Повторите выгрузку.';
    else if (!(status.service_available || status.available)) $('planner-help').textContent = 'Ollama не отвечает. Запустите локальный сервис и установите модель. Ручной режим доступен отдельно.';
    else plannerHelp();
    syncButtons();
  }
  async function refreshMaterials() {
    captureShot(); materials = await api('/director/materials');
    renderEntities(); renderShot();
  }
  function showPlan(record) {
    plan = record;
    $('plan-output').hidden = false; $('plan-prompt').textContent = record.plan.spec.prompt;
    $('plan-label').textContent = (record.plan.planner === 'ollama' ? 'AI · Ollama' : 'Ручной план') +
      (record.plan.token_budget?.status === 'checked' ? ` · T5 ${record.plan.token_budget.tokens}/${record.plan.token_budget.limit}` : '');
    $('plan-warnings').replaceChildren();
    for (const warning of record.plan.warnings || []) $('plan-warnings').append(node('p', warning, 'plan-warning'));
    $('plan-details').textContent = JSON.stringify({ scene_revision: record.revision_id, shot_id: record.plan.shot_id,
      used_materials: record.plan.used_materials, excluded_materials: record.plan.excluded_materials,
      coverage: record.plan.coverage, token_budget: record.plan.token_budget, quality: record.plan.quality,
      provenance: record.plan.provenance, ai_proposal: record.plan.ai_proposal,
      preparations: record.plan.preparations, prompt_refinement: record.plan.prompt_refinement,
      prompt_repair: record.plan.prompt_repair,
      execution_key: record.plan.execution_key }, null, 2);
    syncButtons();
  }
  async function preparePlan() {
    captureShot(); if (!currentShot()) throw new Error('Добавьте план сцены.');
    if (dirty || !projectId) await saveProject();
    if (dirty) throw new Error('Во время сохранения появились новые правки. Сохраните их перед подготовкой.');
    const planner = $('planner').value, model = $('planner-model').value;
    if (planner === 'ollama' && (!model || !(status?.service_available || status?.available))) throw new Error('Подключите Ollama и выберите установленную модель AI.');
    const ticket = edit, owner = projectId;
    notice(planner === 'ollama' ? 'Ollama готовит задание и необходимые материалы. Вычисление может занять некоторое время.' : 'Проверяем данные и собираем задание…');
    let result;
    try { result = await post('/projects/' + owner + '/plans', { revision_id: revisionId, shot_id: selectedShot, planner, model: model || null, settings: readSettings() }); }
    catch (error) { await refreshPlanner().catch(() => {}); throw error; }
    if (ticket !== edit || owner !== projectId) { notice('План сохранён для прежней версии. После ваших правок подготовьте новое задание.'); return; }
    showPlan(result); notice('План подготовлен. Проверьте задание и предупреждения перед генерацией.', 'success');
  }
  async function runPlan() {
    if (!plan || dirty) throw new Error('Сначала подготовьте актуальный план.');
    const result = await post('/projects/' + projectId + '/plans/' + plan.id + '/run', {});
    jobId = result.job.id; persist(); showJob(result.job); startPolling();
    notice('Задание передано существующему движку генерации.', 'success');
  }
  function showJob(job) {
    $('job-panel').hidden = false; $('job-stage').textContent = job.stage || job.status;
    if (Number.isFinite(job.progress)) $('job-progress').value = job.progress;
    else $('job-progress').removeAttribute('value');
    $('job-error').textContent = job.error || '';
    $('cancel-job').disabled = !['queued', 'running'].includes(job.status);
    if (job.status === 'completed') {
      const url = '/api/v1/jobs/' + encodeURIComponent(job.id) + '/result';
      if ($('job-video').getAttribute('src') !== url) $('job-video').src = url;
      $('job-video').hidden = false; $('job-download').href = url; $('job-download').hidden = false;
    } else { $('job-video').hidden = true; $('job-download').hidden = true; }
  }
  function startPolling() {
    if (polling) clearTimeout(polling);
    const id = jobId;
    const poll = async () => {
      try {
        const job = await api('/jobs/' + encodeURIComponent(id));
        if (id !== jobId) return;
        showJob(job);
        if (['queued', 'running'].includes(job.status)) polling = setTimeout(poll, 1500);
      } catch (error) { $('job-error').textContent = error.message; polling = setTimeout(poll, 5000); }
    };
    poll();
  }

  $('new-project').addEventListener('click', () => { newProject(); refreshRevisions().catch(failure); refreshProjects().catch(failure); });
  $('save-project').addEventListener('click', guarded(() => operation(saveProject)));
  $('reload-project').addEventListener('click', guarded(() => operation(async () => {
    if (!projectId) return;
    const result = await api('/projects/' + projectId); applyRevision(result.revision);
    await refreshRevisions(); notice('Загружена актуальная сохранённая версия.');
  })));
  $('add-entity').addEventListener('click', () => {
    captureShot(); const entity = { id: uid(), kind: 'character', name: 'Новый участник', description: '', properties: {}, reference_ids: [] };
    doc.entities.push(entity); renderEntities(); changed();
  });
  $('add-shot').addEventListener('click', () => {
    captureShot(); const shot = emptyShot(doc.shots.length + 1); doc.shots.push(shot); selectedShot = shot.id;
    renderShotPicker(); renderShot(); changed();
  });
  $('remove-shot').addEventListener('click', () => {
    doc.shots = doc.shots.filter(shot => shot.id !== selectedShot); selectedShot = null;
    renderShotPicker(); renderShot(); changed();
  });
  $('shot-picker').addEventListener('change', () => { captureShot(); selectedShot = $('shot-picker').value; renderShot(); plan = null; $('plan-output').hidden = true; syncButtons(); persist(); });
  for (const id of ['project-title', 'project-script', 'project-world', 'project-style', 'facts-json', 'scene-json', 'shot-title', 'shot-time', 'shot-brief', 'shot-frame', 'constraints-json']) {
    $(id).addEventListener('input', () => { captureShot(); if (id === 'shot-title') renderShotPicker(); changed(); });
  }
  for (const id of ['conditioning', 'shot-camera', ...Object.values(materialControls), 'material-references']) $(id).addEventListener('change', () => { captureShot(); changed(); });
  $('constraints-json').addEventListener('change', guarded(() => {
    const value = parseJson($('constraints-json').value, 'Ограничения');
    if (!Array.isArray(value)) throw new Error('Ограничения должны быть массивом.');
    if (currentShot()) currentShot().constraints = value; renderConstraints();
  }));
  $('scene-json').addEventListener('change', guarded(() => { doc.scene = parseJson($('scene-json').value, '3D-сцена'); renderShot(); }));
  $('scene-file').addEventListener('change', guarded(async () => {
    const file = $('scene-file').files[0]; if (!file) return;
    if (file.size > 2 * 1024 ** 2) throw new Error('Manifest сцены должен быть меньше 2 МиБ.');
    const value = parseJson(await file.text(), 'Manifest сцены');
    $('scene-json').value = JSON.stringify(value, null, 2); doc.scene = value; renderShot(); changed();
    notice('Manifest добавлен в черновик. Сохранение проверит геометрию и камеры.');
  }));
  $('upload-material').addEventListener('click', guarded(() => operation(async () => {
    const file = $('upload-file').files[0]; if (!file) throw new Error('Выберите файл материала.');
    const role = $('upload-role').value, form = new FormData(); form.append('file', file); form.append('role', role);
    const result = await api('/assets', { method: 'POST', body: form });
    await refreshMaterials();
    if (currentShot()) {
      if (role === 'reference') Array.from($('material-references').options).forEach(option => { if (option.value === result.id) option.selected = true; });
      else if (materialControls[role]) $(materialControls[role]).value = result.id;
      captureShot(); changed();
    }
    notice('Материал импортирован и добавлен в текущий план.', 'success');
  })));
  $('planner').addEventListener('change', () => { plannerHelp(); changed(); });
  $('planner-model').addEventListener('change', () => { modelChoice = $('planner-model').value; changed(); });
  $('refresh-planner').addEventListener('click', guarded(refreshPlanner));
  $('release-planner').addEventListener('click', guarded(() => operation(async () => {
    const result = await post('/director/release', {});
    await refreshPlanner();
    if (result.released && !status.release_required) notice('Модель Ollama выгружена. Видеогенерация снова доступна.', 'success');
    else throw new Error(status.error || 'Выгрузка Ollama пока не завершена.');
  })));
  for (const id of [...Object.values(settingsControls), 'setting-match-source']) $(id).addEventListener('input', changed);
  $('prepare-plan').addEventListener('click', guarded(() => operation(preparePlan)));
  $('run-plan').addEventListener('click', guarded(() => operation(runPlan)));
  $('cancel-job').addEventListener('click', guarded(async () => {
    if (!jobId) return; const job = await post('/jobs/' + encodeURIComponent(jobId) + '/cancel', {}); showJob(job);
  }));

  function restore() {
    let draft;
    try { draft = JSON.parse(localStorage.getItem(draftKey)); } catch { /* Fresh state below. */ }
    if (!draft || draft.version !== 1 || !draft.document || !Array.isArray(draft.document.shots)) { newProject(); return; }
    doc = draft.document; projectId = draft.projectId || null; revisionId = draft.revisionId || null;
    selectedShot = draft.selectedShot; dirty = !!draft.dirty; entityRaw = draft.entityRaw || {}; shotRaw = draft.shotRaw || {};
    jobId = draft.jobId; modelChoice = draft.model || '';
    renderDocument();
    $('facts-json').value = draft.facts ?? $('facts-json').value;
    $('scene-json').value = draft.scene ?? $('scene-json').value;
    $('planner').value = draft.planner === 'ollama' ? 'ollama' : 'manual';
    for (const [key, id] of Object.entries(settingsControls)) if (draft.settings?.[key] !== undefined) $(id).value = draft.settings[key];
    if (draft.settings?.match_source !== undefined) $('setting-match-source').checked = !!draft.settings.match_source;
    renderShot(); plannerHelp(); syncButtons();
    notice('Локальный черновик восстановлен. Подготовка плана и генерация запускаются только по кнопке.');
    if (jobId) startPolling();
  }
  restore();
  Promise.allSettled([refreshProjects(), refreshRevisions(), refreshMaterials(), refreshPlanner()]).then(results => {
    const failed = results.find(value => value.status === 'rejected'); if (failed) failure(failed.reason);
  });
})();
