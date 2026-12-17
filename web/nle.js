(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  if (!$('nle-editor')) return;
  const timeline = $('nle-timeline'), video = $('nle-video');
  let clips = [], selected = null, position = 0, zoom = 60;
  let undo = [], redo = [], playing = false, lastTick = 0, exportJob = null;
  const clone = value => JSON.parse(JSON.stringify(value));
  const selectedClip = () => clips.find(clip => clip.id === selected);
  const end = () => Math.max(0,...clips.map(clip => clip.start+clip.out_point-clip.in_point));
  const message = text => { $('nle-message').textContent = text; };
  async function api(path, body, form = false) {
    const options = body === undefined ? {} : {method:'POST',body:form ? body : JSON.stringify(body)};
    if (body !== undefined && !form) options.headers = {'Content-Type':'application/json'};
    const response = await fetch('/api/v1'+path,options);
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Ошибка монтажа.');
    return result;
  }
  function remember() {
    undo.push(clone(clips)); if (undo.length>80) undo.shift(); redo = [];
  }
  function project() {
    return {version:1,clips,width:+$('nle-width').value,height:+$('nle-height').value,fps:+$('nle-fps').value};
  }
  function persist() {
    try { localStorage.setItem('vfx-nle-project',JSON.stringify(project())); } catch (_) {}
  }
  function nameOf(clip) { return clip.name || 'Клип'; }
  function time(value) {
    return Math.floor(value/60).toString().padStart(2,'0')+':'+(value%60).toFixed(2).padStart(5,'0');
  }
  function inspect() {
    const clip = selectedClip();
    $('nle-selected-name').textContent = clip ? nameOf(clip) : 'Выберите клип на таймлайне';
    for (const [id,key] of [['start','start'],['in','in_point'],['out','out_point'],['track','track'],['volume','volume']]) {
      $('nle-'+id).disabled = !clip;
      $('nle-'+id).value = clip ? clip[key] : '';
    }
    $('nle-mute').disabled = !clip; $('nle-mute').checked = !!clip?.mute;
    $('nle-delete').disabled = $('nle-split').disabled = !clip;
    $('nle-undo').disabled = !undo.length; $('nle-redo').disabled = !redo.length;
  }
  function preview() {
    const candidates = clips.filter(clip => position>=clip.start && position<clip.start+clip.out_point-clip.in_point);
    const clip = candidates.sort((a,b) => a.track-b.track || clips.indexOf(a)-clips.indexOf(b)).at(-1);
    $('nle-time').textContent = time(position)+' / '+time(end());
    $('nle-seek').max = Math.max(1,end()); $('nle-seek').value = position;
    $('nle-playhead').style.left = (38+position*zoom)+'px';
    if (!clip) { video.pause(); video.style.visibility = 'hidden'; return; }
    video.style.visibility = 'visible'; video.muted = clip.mute; video.volume = Math.min(1,clip.volume);
    const target = clip.in_point+position-clip.start;
    if (video.getAttribute('src') !== clip.url) {
      video.src = clip.url;
      video.onloadedmetadata = () => { video.currentTime = target; if (playing) video.play().catch(() => {}); };
    } else if (Number.isFinite(video.duration) && Math.abs(video.currentTime-target)>0.12) {
      video.currentTime = Math.min(target,video.duration);
    }
    if (playing && video.paused) video.play().catch(() => {});
    if (!playing) video.pause();
  }
  function render() {
    const width = Math.max(700,38+(Math.max(10,end())+2)*zoom);
    timeline.style.width = width+'px';
    $('nle-ruler').replaceChildren();
    const interval = zoom<40 ? 5 : zoom<90 ? 2 : 1;
    for (let second=0;second<=Math.max(10,end())+2;second+=interval) {
      const tick = document.createElement('span'); tick.textContent = second+'с'; tick.style.left = (38+second*zoom)+'px'; $('nle-ruler').append(tick);
    }
    timeline.querySelectorAll('.nle-clip').forEach(element => element.remove());
    clips.forEach(clip => {
      const item = document.createElement('div'); item.className = 'nle-clip'+(clip.id===selected ? ' selected' : '');
      item.tabIndex = 0; item.setAttribute('role','button'); item.setAttribute('aria-label',nameOf(clip));
      item.style.left = (38+clip.start*zoom)+'px'; item.style.width = ((clip.out_point-clip.in_point)*zoom)+'px';
      const title = document.createElement('strong'); title.textContent = nameOf(clip);
      const length = document.createElement('small'); length.textContent = (clip.out_point-clip.in_point).toFixed(2)+'с';
      const left = document.createElement('span'); left.className = 'nle-trim left'; left.dataset.trim = 'left';
      const right = document.createElement('span'); right.className = 'nle-trim right'; right.dataset.trim = 'right';
      item.append(title,length,left,right);
      item.addEventListener('pointerdown',event => drag(event,clip));
      item.addEventListener('keydown',event => {
        if (event.key === 'Enter') { selected = clip.id; position = clip.start; inspect(); preview(); }
      });
      timeline.querySelector('[data-track="'+clip.track+'"]').append(item);
    });
    $('nle-library').replaceChildren();
    if (!clips.length) {
      const hint = document.createElement('p'); hint.className = 'muted'; hint.textContent = 'Нажмите или перетащите видео сюда'; $('nle-library').append(hint);
    }
    clips.forEach(clip => {
      const button = document.createElement('button'); button.type = 'button'; button.textContent = nameOf(clip);
      button.addEventListener('click',() => { selected=clip.id; position=clip.start; render(); });
      $('nle-library').append(button);
    });
    inspect(); preview(); persist();
  }
  function drag(event,clip) {
    if (event.button !== 0) return;
    event.preventDefault(); event.stopPropagation(); remember(); selected=clip.id;
    const original = clone(clip), originX = event.clientX, trim = event.target.dataset.trim;
    function move(current) {
      const delta = (current.clientX-originX)/zoom;
      if (trim === 'right') clip.out_point = Math.min(clip.duration,Math.max(clip.in_point+0.05,original.out_point+delta));
      else if (trim === 'left') {
        const offset = Math.max(-original.in_point,Math.max(-original.start,Math.min(original.out_point-original.in_point-0.05,delta)));
        clip.in_point = original.in_point+offset; clip.start = original.start+offset;
      } else {
        clip.start = Math.max(0,Math.round((original.start+delta)*100)/100);
        const lanes = [...timeline.querySelectorAll('.nle-lane')];
        const lane = lanes.find(element => {const rect=element.getBoundingClientRect(); return current.clientY>=rect.top && current.clientY<rect.bottom;});
        if (lane) clip.track = Number(lane.dataset.track);
      }
      render();
    }
    function up() { window.removeEventListener('pointermove',move); window.removeEventListener('pointerup',up); render(); }
    window.addEventListener('pointermove',move); window.addEventListener('pointerup',up,{once:true}); render();
  }
  async function add(descriptor) {
    if (clips.length>=32) throw new Error('Доступно до 32 клипов в монтаже.');
    let info = descriptor;
    if (!descriptor.ordinal) info = {...descriptor,...await api('/edit-info',descriptor.generation ? {generation:descriptor.generation} : {source:descriptor.source || descriptor.id})};
    if (!Number.isFinite(info.duration) || info.duration<=0) throw new Error('Не удалось прочитать длительность.');
    remember();
    const clip = {id:crypto.randomUUID(),name:info.name,url:info.url,duration:info.duration,
      source:descriptor.generation ? null : descriptor.source || descriptor.id || null,
      generation:descriptor.generation || null,ordinal:descriptor.ordinal || null,
      start:end(),in_point:0,out_point:info.duration,track:0,volume:1,mute:false};
    clips.push(clip); selected=clip.id; position=clip.start; render(); message('Клип добавлен в монтаж.');
  }
  async function upload(files) {
    $('nle-import').disabled = true; message('Импортируем видео…');
    try {
      for (const file of files) {
        const body = new FormData(); body.append('role','editor_source'); body.append('file',file);
        await add(await api('/assets',body,true));
      }
    } catch (error) { message(error.message); }
    finally { $('nle-import').disabled=false; $('nle-files').value=''; }
  }
  $('nle-import').onclick = () => $('nle-files').click();
  $('nle-files').onchange = event => upload([...event.target.files]);
  $('nle-library').addEventListener('click',event => { if (!event.target.closest('button')) $('nle-files').click(); });
  $('nle-library').addEventListener('dragover',event => { event.preventDefault(); event.stopPropagation(); });
  $('nle-library').addEventListener('drop',event => { event.preventDefault(); event.stopPropagation(); upload([...event.dataTransfer.files]); });
  $('nle-source').onclick = () => window.dispatchEvent(new Event('vfx-request-editor-source'));
  window.addEventListener('vfx-editor-input',event => { add(event.detail).catch(error => message(error.message)); });
  window.addEventListener('vfx-add-nle-clip',event => { add(event.detail).catch(error => message(error.message)); });
  function history(backwards) {
    const from = backwards ? undo : redo, to = backwards ? redo : undo;
    if (!from.length) return;
    to.push(clone(clips)); clips=from.pop(); selected=null; render();
  }
  $('nle-undo').onclick = () => history(true); $('nle-redo').onclick = () => history(false);
  $('nle-delete').onclick = () => { if (selectedClip()) {remember(); clips=clips.filter(clip => clip.id!==selected); selected=null; render();} };
  $('nle-split').onclick = () => {
    const clip=selectedClip();
    if (!clip || position<=clip.start+0.05 || position>=clip.start+clip.out_point-clip.in_point-0.05) {message('Поставьте курсор внутри выбранного клипа.'); return;}
    remember(); const cut=clip.in_point+position-clip.start;
    clips.push({...clip,id:crypto.randomUUID(),start:position,in_point:cut}); clip.out_point=cut; render();
  };
  for (const [id,key] of [['start','start'],['in','in_point'],['out','out_point'],['track','track'],['volume','volume'],['mute','mute']]) {
    $('nle-'+id).addEventListener('change',event => {
      const clip=selectedClip(); if (!clip) return;
      const value = key==='mute' ? event.target.checked : Number(event.target.value), original=clone(clip);
      remember(); clip[key]=value;
      if (!Number.isFinite(clip.start) || clip.start<0 || clip.start>21600 || clip.in_point<0 || clip.out_point<=clip.in_point || clip.out_point>clip.duration) {
        Object.assign(clip,original); undo.pop(); message('Проверьте границы клипа.');
      }
      render();
    });
  }
  $('nle-zoom').oninput = event => {zoom=Number(event.target.value);render();};
  $('nle-seek').oninput = event => {position=Number(event.target.value);preview();};
  $('nle-ruler').onclick = event => {position=Math.max(0,Math.min(end(),(event.clientX-timeline.getBoundingClientRect().left-38)/zoom));preview();};
  function tick(now) {
    if (!playing) return;
    position += Math.max(0,(now-lastTick)/1000); lastTick=now;
    if (position>=end()) {position=end();playing=false;$('nle-play').textContent='▶';}
    preview(); if (playing) requestAnimationFrame(tick);
  }
  $('nle-play').onclick = () => {
    if (!clips.length) return;
    playing=!playing; if (position>=end()) position=0;
    $('nle-play').textContent=playing?'Ⅱ':'▶'; lastTick=performance.now();
    if (playing) requestAnimationFrame(tick); else video.pause();
  };
  $('nle-mode-timeline').onclick = () => {document.body.dataset.editorMode='timeline';};
  $('nle-mode-clip').onclick = () => {document.body.dataset.editorMode='clip'; playing=false; video.pause();};
  document.body.dataset.editorMode='timeline';
  window.addEventListener('vfx-page-changed',event => {if (event.detail.page!=='editor') {playing=false;video.pause();$('nle-play').textContent='▶';}});
  window.addEventListener('keydown',event => {
    if (document.body.dataset.page!=='editor' || event.target.closest('input,textarea,select')) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase()==='z') {event.preventDefault();history(!event.shiftKey);}
    if (event.key==='Delete') $('nle-delete').click();
  });
  $('nle-save').onclick = () => {
    const url=URL.createObjectURL(new Blob([JSON.stringify(project(),null,2)],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download='VFX-Studio-montage.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  function restore(value) {
    if (value?.version!==1 || !Array.isArray(value.clips) || value.clips.length>32) throw new Error('Некорректный проект монтажа.');
    for (const clip of value.clips) {
      if (!clip.id || !clip.url?.startsWith('/api/v1/') || !Number.isFinite(clip.duration) || clip.duration<=0 || !Number.isFinite(clip.start) || clip.start<0 || !Number.isFinite(clip.in_point) || !Number.isFinite(clip.out_point) || clip.in_point<0 || clip.out_point<=clip.in_point || clip.out_point>clip.duration || !Number.isInteger(clip.track) || clip.track<0 || clip.track>3 || !Number.isFinite(clip.volume) || clip.volume<0 || clip.volume>3 || typeof clip.mute!=='boolean') throw new Error('Повреждены параметры клипа.');
    }
    remember(); clips=value.clips; selected=null; position=0;
    for (const key of ['width','height','fps']) if (Number.isFinite(value[key])) $('nle-'+key).value=value[key];
    render();
  }
  $('nle-open').onclick = () => $('nle-project-file').click();
  $('nle-project-file').onchange = async event => {
    try {const file=event.target.files[0];if (!file) return;if (file.size>1024*1024) throw new Error('Проект больше 1 МБ.');restore(JSON.parse(await file.text()));}
    catch (error) {message(error.message);} finally {event.target.value='';}
  };
  async function pollExport() {
    if (!exportJob) return;
    try {
      const job=await api('/edit-jobs/'+exportJob);
      $('nle-progress').value=job.progress || 0; message(job.status==='running' ? 'Экспорт MP4 · '+Math.round((job.progress || 0)*100)+'%' : job.error || job.status);
      if (['completed','failed','cancelled'].includes(job.status)) {
        exportJob=null;$('nle-cancel').hidden=true;$('nle-export').disabled=false;
        if (job.asset) {$('nle-download').href=job.asset.url;$('nle-download').hidden=false;message('Монтаж экспортирован.');}
      } else setTimeout(pollExport,600);
    } catch (error) {message(error.message+' Повторяем проверку экспорта…');setTimeout(pollExport,1500);}
  }
  $('nle-export').onclick = async () => {
    if (!clips.length) {message('Добавьте клипы на таймлайн.');return;}
    $('nle-export').disabled=true;$('nle-download').hidden=true;
    try {
      const payload={width:+$('nle-width').value,height:+$('nle-height').value,fps:+$('nle-fps').value,
        clips:clips.map(clip => ({source:clip.source,generation:clip.generation,ordinal:clip.ordinal,start:clip.start,in_point:clip.in_point,out_point:clip.out_point,track:clip.track,volume:clip.volume,mute:clip.mute}))};
      exportJob=(await api('/timeline-edit-jobs',payload)).id;
      $('nle-progress').hidden=false;$('nle-cancel').hidden=false;pollExport();
    } catch (error) {message(error.message);$('nle-export').disabled=false;}
  };
  $('nle-cancel').onclick = async () => {if (exportJob) {try {await api('/edit-jobs/'+exportJob+'/cancel',{});} catch(error) {message(error.message);}}};
  try {const saved=localStorage.getItem('vfx-nle-project');if (saved) restore(JSON.parse(saved));} catch (_) {}
  render();
})();
