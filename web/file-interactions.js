(() => {
  'use strict';
  const announcement = document.createElement('div');
  announcement.className = 'file-feedback'; announcement.hidden = true;
  announcement.setAttribute('role', 'status'); announcement.setAttribute('aria-live', 'polite');
  document.body.append(announcement);
  let timer;
  function notify(text) {
    announcement.textContent = text; announcement.hidden = false;
    clearTimeout(timer); timer = setTimeout(() => { announcement.hidden = true; }, 6000);
  }
  function allowed(input, file) {
    const rules = input.accept.toLowerCase().split(',').map(x => x.trim()).filter(Boolean);
    const inferred = file.type || ({png:'image/png',jpg:'image/jpeg',jpeg:'image/jpeg',webp:'image/webp',json:'application/json'})[file.name.split('.').pop().toLowerCase()] || '';
    return !rules.length || rules.some(rule => rule.startsWith('.')
      ? file.name.toLowerCase().endsWith(rule)
      : rule.endsWith('/*') ? inferred.startsWith(rule.slice(0, -1)) : inferred === rule)
      // Windows sometimes provides no MIME type for otherwise valid files.
      || (rules.includes('video/*') && /\.(mp4|mov|mkv|avi|webm|m4v|mpeg|mpg)$/i.test(file.name));
  }
  function available(input) {
    if (!input || input.disabled || input.matches(':disabled')) {
      notify('Дождитесь завершения текущего импорта или операции.'); return false;
    }
    return true;
  }
  const validated = new Set();
  function bind(zone, input, {click = true, title = 'Нажмите или перетащите файл сюда'} = {}) {
    if (!zone || !input) return;
    zone.classList.add('file-dropzone'); zone.dataset.fileHint = title;
    if (!validated.has(input)) {
      validated.add(input);
      input.addEventListener('change', event => {
        const files = input.files;
        if (!files.length) return;
        if (files.length > 1 || !allowed(input, files[0])) {
          event.stopImmediatePropagation(); input.value = '';
          notify(files.length > 1 ? 'Перенесите один файл в нужную область.' : 'Формат не подходит для этой области. Допустимо: ' + input.accept);
        }
      }, true);
    }
    if (click) {
      zone.tabIndex = 0; zone.setAttribute('role', 'button'); zone.setAttribute('aria-label', title);
      zone.addEventListener('click', event => {
        if (event.target.closest('button,a,input,video,select,textarea')) return;
        event.preventDefault();
        if (available(input)) { input.value = ''; input.click(); }
      });
      zone.addEventListener('keydown', event => {
        if (event.target !== zone || !['Enter', ' '].includes(event.key)) return;
        event.preventDefault(); if (available(input)) { input.value = ''; input.click(); }
      });
    }
    let depth = 0;
    const isFile = event => Array.from(event.dataTransfer?.types || []).includes('Files');
    zone.addEventListener('dragenter', event => {
      if (!isFile(event)) return;
      event.preventDefault(); event.stopPropagation(); depth++; zone.classList.add('dragover');
    });
    zone.addEventListener('dragover', event => {
      if (!isFile(event)) return;
      event.preventDefault(); event.stopPropagation(); event.dataTransfer.dropEffect = input.disabled ? 'none' : 'copy';
    });
    zone.addEventListener('dragleave', event => {
      event.stopPropagation(); depth = Math.max(0, depth - 1);
      if (!depth) zone.classList.remove('dragover');
    });
    zone.addEventListener('drop', event => {
      if (!isFile(event)) return;
      event.preventDefault(); event.stopPropagation(); depth = 0; zone.classList.remove('dragover');
      if (!available(input)) return;
      const files = event.dataTransfer.files;
      if (files.length !== 1) { notify('Перенесите один файл в нужную область.'); return; }
      if (!allowed(input, files[0])) { notify('Формат не подходит для этой области. Допустимо: ' + input.accept); return; }
      const transfer = new DataTransfer(); transfer.items.add(files[0]);
      input.files = transfer.files; input.dispatchEvent(new Event('change', {bubbles:true}));
    });
  }
  document.querySelectorAll('.upload-card[data-role]').forEach(zone => {
    const name = zone.querySelector('strong')?.textContent || 'Материал';
    bind(zone, zone.querySelector('input[type=file]'), {title:name + ': нажмите для выбора или перетащите файл'});
  });
  const byId = id => document.getElementById(id);
  bind(byId('viewer'), byId('file-source'), {click:false, title:'Перетащите исходное видео на холст'});
  bind(byId('viewer-empty'), byId('file-source'), {title:'Добавить исходное видео: нажмите или перетащите на холст'});
  bind(byId('edit-empty'), byId('edit-file'), {title:'Открыть видео: нажмите или перетащите файл'});
  bind(byId('edit-source-name'), byId('edit-file'), {title:'Заменить видео редактора: нажмите или перетащите файл'});
  bind(document.querySelector('.editor-monitor'), byId('edit-file'), {click:false, title:'Перетащите видео в редактор'});
  bind(document.querySelector('.edge-toolbar > div'), byId('edge-file'), {title:'Источник контуров: нажмите или перетащите видео'});
  bind(byId('edge-source-preview')?.parentElement, byId('edge-file'), {title:'Источник контуров: нажмите или перетащите видео'});
  bind(byId('tracking-name'), byId('tracking-file'), {title:'Трекинг: нажмите или перетащите JSON из Blender'});
  bind(byId('tracking-source-name'), byId('tracking-video-file'), {title:'Просмотр трекинга: нажмите или перетащите видео'});
  // Never let a misplaced file navigate away from unsaved work.
  window.addEventListener('dragover', event => {
    if (Array.from(event.dataTransfer?.types || []).includes('Files')) event.preventDefault();
  });
  window.addEventListener('drop', event => {
    if (!Array.from(event.dataTransfer?.types || []).includes('Files')) return;
    event.preventDefault(); notify('Перетащите файл на область исходника, маски, референса или другого материала.');
  });
})();
