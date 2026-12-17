(() => {
  'use strict';

  const byId = id => document.getElementById(id);
  const form = byId('resources-form');
  if (!form) return;
  const ram = byId('resource-ram');
  const percent = byId('resource-cpu-percent');
  const number = byId('resource-cpu-number');
  const threads = byId('resource-cpu-threads');
  const allCores = byId('resource-all-cores');
  const preset = byId('resources-all');
  const save = byId('resources-save');
  const refresh = byId('resources-refresh');
  const status = byId('resources-status');
  const error = byId('resources-error');
  const turbo = byId('resource-turbo-enabled');
  const turboTarget = byId('resource-turbo-target');
  const turboReserve = byId('resource-turbo-reserve');
  let loading = false;
  let saving = false;
  let current = null;
  let customThreads = 1;
  let latestJob = null;

  function clearMessage() {
    status.textContent = '';
    error.textContent = '';
    error.hidden = true;
  }

  function showError(problem) {
    status.textContent = '';
    error.textContent = problem instanceof Error ? problem.message : String(problem);
    error.hidden = false;
  }

  function controls() {
    const busy = loading || saving || !current;
    const cpuSupported = !!current && current.system.cpu_limit_supported;
    const ramSupported = !!current && current.system.ram_limit_supported;
    const turboSupported = !!current && current.system.turbo_supported === true;
    ram.disabled = busy || !ramSupported;
    percent.disabled = number.disabled = busy || !cpuSupported;
    allCores.disabled = busy || turbo.checked;
    threads.disabled = busy || allCores.checked || turbo.checked;
    turbo.disabled = busy || !turboSupported;
    turboTarget.disabled = turboReserve.disabled = busy || !turboSupported || !turbo.checked;
    preset.disabled = busy;
    save.disabled = busy;
    refresh.disabled = loading || saving;
    save.textContent = saving ? 'Сохраняем…' : 'Сохранить настройки';
    form.setAttribute('aria-busy', String(loading || saving));
  }

  function settings() {
    const ramValue = ram.value.trim();
    const cpuValue = number.value.trim();
    const threadValue = allCores.checked || turbo.checked ? '0' : threads.value.trim();
    const targetValue = turboTarget.value.trim();
    const reserveValue = turboReserve.value.trim();
    const result = {
      ram_limit_gb: Number(ramValue),
      cpu_percent: Number(cpuValue),
      cpu_threads: Number(threadValue),
      turbo_enabled: turbo.checked,
      turbo_cpu_target: Number(targetValue),
      turbo_reserve_gb: Number(reserveValue)
    };
    if (!ramValue || !Number.isFinite(result.ram_limit_gb) || result.ram_limit_gb < 0 ||
        (result.ram_limit_gb > 0 && result.ram_limit_gb < .125))
      throw new Error('Укажите предел RAM в ГБ: 0 или число не меньше 0,125.');
    const maximumRam = (current.system.total_ram_bytes - 2097152) / 1073741824;
    if (Number.isFinite(current.system.total_ram_bytes) && current.system.total_ram_bytes > 2097152 &&
        result.ram_limit_gb > maximumRam)
      throw new Error('Предел RAM превышает объём физической памяти компьютера: ' + gib(current.system.total_ram_bytes) + '.');
    if (!cpuValue || !Number.isInteger(result.cpu_percent) || result.cpu_percent < 1 || result.cpu_percent > 100)
      throw new Error('Максимальная загрузка CPU должна быть целым числом от 1 до 100%.');
    if (!threadValue || !Number.isInteger(result.cpu_threads) || result.cpu_threads < 0 || result.cpu_threads > current.system.logical_cpus)
      throw new Error('Количество потоков должно быть от 0 до ' + current.system.logical_cpus + '.');
    if (!targetValue || !Number.isInteger(result.turbo_cpu_target) || result.turbo_cpu_target < 10 || result.turbo_cpu_target > 99)
      throw new Error('Целевая загрузка всего ПК для Turbo должна быть целым числом от 10 до 99%.');
    if (!reserveValue || !Number.isFinite(result.turbo_reserve_gb) || result.turbo_reserve_gb < .5 || result.turbo_reserve_gb > 65536)
      throw new Error('Запас памяти для Turbo должен быть от 0,5 до 65536 ГБ.');
    if (result.turbo_enabled && Number.isFinite(current.system.total_ram_bytes) &&
        result.turbo_reserve_gb >= current.system.total_ram_bytes / 1073741824 - .125)
      throw new Error('Запас памяти для Turbo должен оставлять генератору больше 0,125 ГБ физической RAM.');
    if (result.turbo_enabled && current.system.turbo_supported !== true)
      throw new Error('Turbo недоступен на этой системе.');
    return result;
  }

  function validateReply(reply) {
    const value = reply && reply.settings;
    const system = reply && reply.system;
    if (!value || !system || !Number.isFinite(value.ram_limit_gb) || value.ram_limit_gb < 0 ||
        !Number.isInteger(value.cpu_percent) || value.cpu_percent < 1 || value.cpu_percent > 100 ||
        !Number.isInteger(value.cpu_threads) || value.cpu_threads < 0 ||
        typeof value.turbo_enabled !== 'boolean' ||
        !Number.isFinite(value.turbo_reserve_gb) || value.turbo_reserve_gb < .5 || value.turbo_reserve_gb > 65536 ||
        !Number.isInteger(value.turbo_cpu_target) || value.turbo_cpu_target < 10 || value.turbo_cpu_target > 99 ||
        !Number.isInteger(system.logical_cpus) || system.logical_cpus < 1 ||
        value.cpu_threads > system.logical_cpus ||
        typeof system.cpu_limit_supported !== 'boolean' || typeof system.ram_limit_supported !== 'boolean')
      throw new Error('Движок вернул некорректные настройки ресурсов.');
    return reply;
  }

  function gib(bytes) {
    return Number.isFinite(bytes) && bytes >= 0 ? (bytes / 1073741824).toLocaleString('ru-RU', {maximumFractionDigits: 1}) + ' ГБ' : 'нет данных';
  }

  function render(reply) {
    current = validateReply(reply);
    const system = reply.system;
    ram.value = String(reply.settings.ram_limit_gb);
    percent.value = number.value = String(reply.settings.cpu_percent);
    threads.value = String(reply.settings.cpu_threads);
    threads.max = String(system.logical_cpus);
    if (Number.isFinite(system.total_ram_bytes) && system.total_ram_bytes > 2097152)
      ram.max = String((system.total_ram_bytes - 2097152) / 1073741824);
    allCores.checked = reply.settings.cpu_threads === 0;
    customThreads = reply.settings.cpu_threads || system.logical_cpus;
    turbo.checked = reply.settings.turbo_enabled;
    turboTarget.value = String(reply.settings.turbo_cpu_target);
    turboReserve.value = String(reply.settings.turbo_reserve_gb);
    if (Number.isFinite(system.total_ram_bytes) && system.total_ram_bytes > .625 * 1073741824)
      turboReserve.max = String(system.total_ram_bytes / 1073741824 - .125 - .000001);
    if (turbo.checked) { allCores.checked = true; threads.value = '0'; }
    const physical = Number.isInteger(system.physical_cpus) && system.physical_cpus > 0 ?
      ' · физических ядер: ' + system.physical_cpus : '';
    byId('resources-system').textContent = 'RAM: ' + gib(system.total_ram_bytes) +
      ' · доступно: ' + gib(system.available_ram_bytes) + ' · логических ядер: ' + system.logical_cpus + physical;
    byId('resource-ram-note').textContent = system.ram_limit_supported ? '0 — без ограничения; минимум 0,125 ГБ.' :
      'Ограничение RAM недоступно на этой системе.';
    byId('resource-cpu-note').textContent = system.cpu_limit_supported ?
      'Верхняя граница нагрузки, а не заданная постоянная загрузка.' :
      'Ограничение процентов CPU недоступно на этой системе; выбор потоков доступен.';
    byId('resource-threads-note').textContent = '0 — все ' + system.logical_cpus + ' доступных логических ядер.';
    byId('resource-turbo-note').textContent = system.turbo_supported === true ?
      'Turbo включает все ядра, максимум CPU 100% и RAM без фиксированного лимита. Нагрузка регулируется по состоянию ПК, RAM используется с запасом для системы. GPU работает без искусственного ограничения; фактическая загрузка зависит от этапа генерации.' :
      'Turbo недоступен на этой системе. Для него нужны поддержка ограничения CPU и мониторинга памяти Windows.';
    byId('resource-memory-explanation').hidden = !system.ram_limit_supported;
    byId('resources-apply-note').textContent = reply.active_job ?
      'Генерация уже выполняется: её ресурсы не изменятся. Настройки применятся к следующему запуску или продолжению.' :
      'Настройки применяются к следующему запуску или продолжению AI-генерации.';
    renderTelemetry();
  }

  function renderTelemetry() {
    const box = byId('resource-turbo-telemetry');
    const title = byId('resource-turbo-state');
    const metrics = byId('resource-turbo-metrics');
    const gpus = byId('resource-turbo-gpus');
    const reason = byId('resource-turbo-reason');
    const running = latestJob && ['queued', 'running'].includes(latestJob.status);
    const live = running && latestJob.resource_turbo;
    metrics.textContent = '';
    gpus.textContent = '';
    if (!live || typeof live !== 'object') {
      box.setAttribute('data-state', 'idle');
      const enabled = running && latestJob.resources && latestJob.resources.turbo_enabled === true;
      title.textContent = running ? enabled ? 'Ожидаем данные Turbo' : 'Текущая генерация без Turbo' : turbo.checked ? 'Turbo готов к следующей генерации' : 'Turbo выключен';
      reason.textContent = running ? enabled ? 'Мониторинг появится, когда генератор запустит Turbo.' :
        'Изменения настроек применяются к следующей задаче.' :
        turbo.checked ? 'Сохраните настройки. Во время генерации здесь появятся фактическая нагрузка ПК и текущий предел CPU.' :
        'Включите Turbo и сохраните настройки для следующей генерации.';
      return;
    }
    const labels = {running: 'Turbo регулирует нагрузку', headroom: 'Turbo освобождает ресурсы для системы',
      memory_pressure: 'Turbo снижает нагрузку: мало памяти', waiting: 'Turbo ждёт освобождения памяти',
      error: 'Ошибка мониторинга Turbo', stopped: 'Turbo остановлен'};
    const reasons = {target: 'Поддерживаем целевую нагрузку с учётом выбранного максимума CPU.',
      cpu_headroom: 'Другие процессы заняли CPU; генератор снижает свой предел.',
      memory_reserve: 'Свободная память приближается к резерву; снижаем нагрузку.',
      critical_memory: 'Запас памяти исчерпан; нагрузка ограничена до освобождения памяти.',
      monitor_error: 'Не удалось обновить данные о ресурсах. Проверьте подробности задачи.',
      stopped: 'Мониторинг этой генерации остановлен.'};
    box.setAttribute('data-state', Object.prototype.hasOwnProperty.call(labels, live.state) ? live.state : 'running');
    title.textContent = Object.prototype.hasOwnProperty.call(labels, live.state) ? labels[live.state] : 'Turbo регулирует нагрузку';
    const values = [];
    if (Number.isFinite(live.system_cpu_percent)) values.push('CPU всего ПК: ' + Math.round(live.system_cpu_percent) + '%');
    if (Number.isFinite(live.cpu_ceiling_percent)) values.push('Предел генератора: ' + Math.round(live.cpu_ceiling_percent) + '%');
    if (Number.isFinite(live.worker_cpu_percent)) values.push('CPU генератора: ' + Math.round(live.worker_cpu_percent) + '%');
    if (latestJob.resource_usage && Number.isFinite(latestJob.resource_usage.resident_ram_mb))
      values.push('RAM генератора: ' + (latestJob.resource_usage.resident_ram_mb / 1024).toLocaleString('ru-RU', {maximumFractionDigits: 1}) + ' ГБ');
    if (Number.isFinite(live.available_ram_gb)) values.push('Свободно RAM: ' + live.available_ram_gb.toLocaleString('ru-RU', {maximumFractionDigits: 1}) + ' ГБ');
    if (Number.isFinite(live.available_commit_gb)) values.push('Доступно с подкачкой: ' + live.available_commit_gb.toLocaleString('ru-RU', {maximumFractionDigits: 1}) + ' ГБ');
    if (Number.isFinite(live.reserve_gb)) values.push('Резерв: ' + live.reserve_gb.toLocaleString('ru-RU', {maximumFractionDigits: 1}) + ' ГБ');
    metrics.textContent = values.join(' · ');
    const graphics = [];
    for (const gpu of Array.isArray(live.gpus) ? live.gpus : []) {
      if (!gpu || typeof gpu !== 'object') continue;
      const parts = ['GPU ' + (Number.isInteger(gpu.index) ? gpu.index : graphics.length + 1)];
      if (typeof gpu.name === 'string' && gpu.name) parts[0] += ' · ' + gpu.name;
      parts.push(Number.isFinite(gpu.utilization_percent) ? 'загрузка ' + Math.round(gpu.utilization_percent) + '%' : 'загрузка: нет данных');
      if (Number.isFinite(gpu.memory_used_mb) && Number.isFinite(gpu.memory_total_mb))
        parts.push('VRAM ' + (gpu.memory_used_mb / 1024).toLocaleString('ru-RU', {maximumFractionDigits: 1}) +
          ' / ' + (gpu.memory_total_mb / 1024).toLocaleString('ru-RU', {maximumFractionDigits: 1}) + ' ГБ');
      graphics.push(parts.join(' · '));
    }
    gpus.textContent = graphics.length ? graphics.join(' | ') + '. Данные GPU включают все процессы.' : 'GPU: нет данных мониторинга.';
    reason.textContent = Object.prototype.hasOwnProperty.call(reasons, live.reason) ? reasons[live.reason] : 'Данные обновляются во время работы генератора.';
  }

  async function request(options) {
    const response = await fetch('/api/v1/resources', options);
    let body;
    try { body = await response.json(); }
    catch (_) { throw new Error('Не удалось прочитать ответ движка о ресурсах.'); }
    if (!response.ok) {
      const detail = body && body.detail;
      const message = typeof detail === 'string' ? detail : Array.isArray(detail) ?
        detail.map(item => item.msg || 'Некорректное значение').join('; ') : 'Ошибка настройки ресурсов';
      throw new Error(message);
    }
    return validateReply(body);
  }

  async function load() {
    if (loading || saving) return;
    loading = true;
    clearMessage();
    controls();
    try { render(await request()); }
    catch (problem) { showError(problem); }
    finally { loading = false; controls(); }
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (loading || saving || !current) return;
    clearMessage();
    let value;
    try { value = settings(); }
    catch (problem) { showError(problem); return; }
    saving = true;
    controls();
    try {
      render(await request({method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(value)}));
      status.textContent = 'Сохранено. Настройки применятся при следующем запуске или продолжении генерации.';
    } catch (problem) { showError(problem); }
    finally { saving = false; controls(); }
  });

  percent.addEventListener('input', () => { number.value = percent.value; clearMessage(); });
  number.addEventListener('input', () => {
    const value = Number(number.value);
    if (Number.isInteger(value) && value >= 1 && value <= 100) percent.value = number.value;
    clearMessage();
  });
  ram.addEventListener('input', clearMessage);
  turboTarget.addEventListener('input', clearMessage);
  turboReserve.addEventListener('input', clearMessage);
  turbo.addEventListener('change', () => {
    if (turbo.checked) {
      allCores.checked = true;
      threads.value = '0';
      ram.value = '0';
      if (current && current.system.cpu_limit_supported) percent.value = number.value = '100';
    }
    clearMessage();
    controls();
    renderTelemetry();
  });
  threads.addEventListener('input', () => {
    const value = Number(threads.value);
    if (Number.isInteger(value) && value > 0) customThreads = value;
    allCores.checked = threads.value !== '' && value === 0;
    clearMessage();
    controls();
  });
  allCores.addEventListener('change', () => {
    threads.value = allCores.checked ? '0' : String(customThreads);
    clearMessage();
    controls();
  });
  preset.addEventListener('click', () => {
    if (loading || saving || !current) return;
    if (current.system.cpu_limit_supported) percent.value = number.value = '100';
    allCores.checked = true;
    threads.value = '0';
    clearMessage();
    controls();
  });
  refresh.addEventListener('click', load);
  window.addEventListener('vfx-job-status', event => {
    if (!event.detail || typeof event.detail !== 'object') return;
    // Ignore history selections while an active generator supplies telemetry.
    if (latestJob && ['queued', 'running'].includes(latestJob.status) &&
        event.detail.id !== latestJob.id && !['queued', 'running'].includes(event.detail.status)) return;
    latestJob = event.detail;
    renderTelemetry();
  });
  load();
})();
