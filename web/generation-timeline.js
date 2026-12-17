(() => {
  'use strict';
  const panel = document.getElementById('generation-timeline');
  if (!panel) return;
  const strip = document.getElementById('generation-parts');
  const estimate = document.getElementById('generation-eta');
  const player = document.getElementById('part-player');
  const caption = document.getElementById('part-caption');
  let job = null, loading = false, next = false, selected = null;
  function duration(value) {
    if (value == null) return 'уточняется';
    const seconds = Math.max(0,Math.ceil(value));
    return seconds<60 ? seconds+' с' : Math.floor(seconds/60)+' мин '+seconds%60+' с';
  }
  async function refresh() {
    if (!job) return;
    if (loading) { next = true; return; }
    loading = true;
    const id = job.id;
    try {
      const response = await fetch('/api/v1/jobs/'+id+'/timeline',{cache:'no-store'});
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || 'Не удалось прочитать части.');
      if (job.id !== id) return;
      panel.hidden = false;
      estimate.textContent = result.status === 'completed' ? 'Генерация завершена'
        : result.parts.length && result.parts.every(part => part.status==='completed') ? 'Части готовы · собираем итоговое видео'
        : result.estimated_from_chunks ? 'До конца ≈ '+duration(result.eta_seconds)+' · оценка обновляется'
        : 'Оценка времени появится после первой готовой части';
      strip.replaceChildren();
      result.parts.forEach(part => {
        const item = document.createElement('div');
        item.className = 'render-part '+part.status;
        item.style.flexGrow = part.duration;
        const button = document.createElement('button');
        button.type = 'button';
        button.disabled = !part.url;
        button.textContent = 'Часть '+part.ordinal;
        button.title = part.url ? 'Смотреть готовый отрывок' : 'Отрывок ещё рассчитывается';
        button.addEventListener('click',() => {
          selected = part; player.src = part.url; player.hidden = false;
          caption.textContent = 'Часть '+part.ordinal+' · '+part.first_frame+'–'+part.last_frame+' кадров';
          document.getElementById('part-to-editor').hidden = false;
          player.play().catch(() => {});
        });
        const info = document.createElement('small');
        info.textContent = part.status === 'completed' ? 'Готово · '+part.duration.toFixed(2)+' с'
          : part.status === 'running' ? Math.round(part.progress*100)+'% · ≈ '+duration(part.eta_seconds)
          : part.status === 'queued' ? 'Ожидает · ≈ '+duration(part.eta_seconds) : 'Остановлено';
        const meter = document.createElement('progress');
        meter.max = 1; meter.value = part.progress;
        meter.setAttribute('aria-label','Часть '+part.ordinal);
        item.append(button,info,meter); strip.append(item);
      });
    } catch (error) { estimate.textContent = error.message; }
    finally {
      loading = false;
      if (next) { next = false; refresh(); }
    }
  }
  document.getElementById('part-to-editor').addEventListener('click',() => {
    if (!selected || !job) return;
    window.dispatchEvent(new CustomEvent('vfx-add-nle-clip',{detail:{
      generation:job.id,ordinal:selected.ordinal,name:'Часть '+selected.ordinal,
      url:selected.url,duration:selected.duration
    }}));
    window.dispatchEvent(new CustomEvent('vfx-navigate',{detail:{page:'editor'}}));
  });
  window.addEventListener('vfx-job-status',event => {
    if (job?.id !== event.detail.id) {
      selected = null; player.pause(); player.removeAttribute('src'); player.hidden = true;
      document.getElementById('part-to-editor').hidden = true; caption.textContent = '';
    }
    job = event.detail; refresh();
  });
})();
