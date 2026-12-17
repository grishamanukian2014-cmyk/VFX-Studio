(() => {
'use strict';
const $=id=>document.getElementById(id), api='/api/v1', video=$('tracking-video'), canvas=$('tracking-canvas'), panel=$('tracking-panel');
const ctx=canvas.getContext('2d');
let data=null, asset=null, tracks=[], source=null, studioSource=null, previewOverride=false;
let frame=0, baseFrame=0, videoReady=false, videoError=false, busy=false, loading=false, revision=0, frameCallback=null;
let controller=null, closed=false, pendingAssetId=null;
const trackingPage=document.querySelector?.('[data-page="tracking"]');
let pageVisible=!trackingPage || !trackingPage.hidden;
function localUrl(value) {
  if (typeof value!=='string' || !value) return null;
  try { const url=new URL(value,location.href); return url.origin===location.origin && ['http:','https:'].includes(url.protocol)?url.href:null; }
  catch { return null; }
}
async function request(path,options={}) {
  const response=await fetch(api+path,options), body=await response.json();
  if (!response.ok) throw new Error(Array.isArray(body.detail)?body.detail.map(item=>item.msg).join('\n'):body.detail || 'Не удалось загрузить трекинг.');
  return body;
}
function error(message='') { $('tracking-error').textContent=message; $('tracking-error').hidden=!message; }
function offset() { const value=Number($('tracking-offset').value); return Number.isSafeInteger(value)?Math.max(-1000000,Math.min(1000000,value)):0; }
function firstVideoFrame() { return baseFrame+offset(); }
function playbackFps() { const fps=Number(source?.fps); return Number.isFinite(fps) && fps>0?fps:data?.fps || 24; }
function videoFrame(time=video.currentTime) { return data?Math.round(time*playbackFps())+firstVideoFrame():0; }
function syncButtons() {
  $('tracking-pick').disabled=busy; $('tracking-video-pick').disabled=busy;
  $('tracking-current').disabled=busy || !studioSource;
  $('tracking-clear').disabled=busy || (!asset && !loading);
  const disabled=!data || loading;
  for (const id of ['tracking-prev','tracking-next','tracking-frame','tracking-all','tracking-none']) $(id).disabled=disabled;
  $('tracking-play').disabled=!source || !videoReady || videoError;
  $('tracking-play').textContent=video.paused?'▶ Воспроизвести':'❚❚ Пауза';
}
function updateAlignment() {
  const messages=[];
  if (!data) { $('tracking-alignment').textContent=''; $('tracking-warning').hidden=true; return; }
  if (source) {
    const original=typeof source.name==='string' && typeof data.source_name==='string' && !!data.source_name && source.name.toLowerCase()===data.source_name.toLowerCase();
    baseFrame=original && Number.isSafeInteger(data.source_frame_start)?data.source_frame_start:data.frame_start;
    $('tracking-alignment').textContent=`Первый кадр видео → кадр сцены ${firstVideoFrame()} · ${playbackFps()} FPS просмотра. Смещение меняет привязку к исходнику.`;
    const sourceFps=Number(source.fps);
    if (Number.isFinite(sourceFps) && sourceFps>0 && Math.abs(sourceFps-data.fps)>Math.max(.001,data.fps*.0001)) messages.push(`FPS видео (${sourceFps.toFixed(3)}) отличается от клипа трекинга (${data.fps}). Точки привязаны по номерам кадров; после изменения FPS проверьте соответствие.`);
    const width=video.videoWidth || Number(source.width), height=video.videoHeight || Number(source.height);
    if (width>0 && height>0 && Math.abs((width/height)/(data.width/data.height)-1)>.01) messages.push('Пропорции видео отличаются от клипа трекинга. Проверьте исходник: после обрезки или поворота точки могут не совпадать.');
    if (data.source_name && !original) messages.push(`Трекинг из «${data.source_name}». Для видео с другим началом установите смещение кадров.`);
    if (videoError) messages.push('Браузер не воспроизводит это видео. Точки показаны отдельно; для совмещения используйте MP4 H.264.');
  } else {
    baseFrame=data.frame_start;
    $('tracking-alignment').textContent=`Кадры сцены ${data.frame_start}–${data.frame_end} · ${data.fps} FPS. Видео для совмещения не выбрано.`;
  }
  $('tracking-warning').textContent=messages.join('\n'); $('tracking-warning').hidden=!messages.length;
}
function fitRect() {
  const bounds=canvas.getBoundingClientRect(), width=Math.max(1,bounds.width), height=Math.max(1,bounds.height);
  const contentWidth=videoReady && !videoError?video.videoWidth:data?.width || 1;
  const contentHeight=videoReady && !videoError?video.videoHeight:data?.height || 1;
  const scale=Math.min(width/contentWidth,height/contentHeight), w=contentWidth*scale,h=contentHeight*scale;
  return {width,height,left:(width-w)/2,top:(height-h)/2,w,h};
}
function draw(next=frame) {
  if (!ctx || closed) return;
  if (Number.isSafeInteger(next)) frame=next;
  const rect=fitRect(), ratio=Math.min(window.devicePixelRatio || 1,2);
  canvas.width=Math.round(rect.width*ratio); canvas.height=Math.round(rect.height*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0); ctx.clearRect(0,0,rect.width,rect.height);
  $('tracking-frame-value').textContent=data?`Кадр ${frame}`:'Кадр —';
  if (data) $('tracking-frame').value=String(Math.max(data.frame_start,Math.min(data.frame_end,frame)));
  let found=0, selected=0;
  for (const track of tracks) {
    const present=track.points.has(frame);
    track.row.dataset.missing=String(!present); track.status.textContent=present?'':'нет на кадре';
    if (track.selected) { selected++; if (present) found++; }
  }
  $('tracking-count').textContent=data?`${found} на кадре / ${selected} выбрано`:'—';
  if (!data || !panel.open || !$('tracking-visible').checked || (videoReady && video.seeking)) return;
  const size=Math.max(2,Math.min(12,Number($('tracking-size').value) || 5));
  const color=/^#[0-9a-f]{6}$/i.test($('tracking-color').value)?$('tracking-color').value:'#78d8b5';
  const trail=Math.max(0,Math.min(120,Math.floor(Number($('tracking-trail').value) || 0)));
  const position=point=>[rect.left+point.x*rect.w,rect.top+point.y*rect.h];
  ctx.save(); ctx.beginPath(); ctx.rect(rect.left,rect.top,rect.w,rect.h); ctx.clip();
  ctx.strokeStyle=color; ctx.fillStyle=color; ctx.lineWidth=1.5; ctx.font='11px Segoe UI, sans-serif';
  for (const track of tracks) {
    if (!track.selected) continue;
    const point=track.points.get(frame);
    // Missing Blender markers are genuine gaps. Never invent a point or a
    // segment across an occluded/untracked frame, including in the trail.
    if (!point) continue;
    if (trail) {
      let previous=null; ctx.globalAlpha=.5; ctx.beginPath();
      for (let f=frame-trail;f<=frame;f++) {
        const p=track.points.get(f);
        if (!p) { previous=null; continue; }
        const [x,y]=position(p);
        if (previous) ctx.lineTo(x,y); else ctx.moveTo(x,y);
        previous=p;
      }
      ctx.stroke(); ctx.globalAlpha=1;
    }
    const [x,y]=position(point);
    ctx.beginPath(); ctx.arc(x,y,size,0,Math.PI*2); ctx.fill();
    ctx.strokeStyle='#0c0e12'; ctx.lineWidth=1; ctx.stroke(); ctx.strokeStyle=color; ctx.lineWidth=1.5;
    if ($('tracking-labels').checked) { ctx.lineWidth=3; ctx.strokeStyle='#0c0e12'; ctx.strokeText(track.name,x+size+4,y-4); ctx.fillText(track.name,x+size+4,y-4); ctx.strokeStyle=color; ctx.lineWidth=1.5; }
  }
  ctx.restore();
}
function clearVideo() {
  video.pause();
  if (frameCallback!==null && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameCallback);
  frameCallback=null; videoReady=false; videoError=false;
  video.removeAttribute('src'); video.load(); video.hidden=true;
}
function followFrames() {
  if (frameCallback!==null || !video.requestVideoFrameCallback || !source || closed || !pageVisible) return;
  frameCallback=video.requestVideoFrameCallback((_,metadata)=>{
    frameCallback=null;
    if (source && videoReady && data && pageVisible) draw(videoFrame(metadata.mediaTime));
    if (source && !closed && pageVisible) followFrames();
  });
}
function chooseSource(next,override=false) {
  if (next && (!next.id || !localUrl(next.url))) { error('Некорректная ссылка на видео для просмотра.'); return; }
  const unchanged=source?.id===next?.id;
  previewOverride=override;
  if (!unchanged) { clearVideo(); source=next || null; }
  $('tracking-source-name').textContent=source?`${source.name || 'Видео'}${override?' · только для просмотра':''}`:'Можно просматривать точки без видео';
  if (!unchanged && source) { video.src=localUrl(source.url); video.hidden=false; }
  updateAlignment();
  if (!unchanged) frame=data?firstVideoFrame():0;
  $('tracking-empty').hidden=!!source || !!data;
  draw(); syncButtons();
}
function parseTracks(body) {
  if (body?.format!=='vfx-studio-tracking' || body.version!==1 || body.coordinates!=='normalized_top_left' || !Array.isArray(body.tracks)) throw new Error('Поддерживается JSON трекинга, экспортированный плагином VFX Studio AI для Blender.');
  if (!Number.isInteger(body.width) || body.width<1 || !Number.isInteger(body.height) || body.height<1 || !Number.isFinite(body.fps) || body.fps<=0 || !Number.isSafeInteger(body.frame_start) || !Number.isSafeInteger(body.frame_end) || body.frame_end<body.frame_start) throw new Error('В трекинге некорректные размер, FPS или диапазон кадров.');
  const ids=new Set();
  return body.tracks.map(track=>{
    if (typeof track.id!=='string' || !track.id || ids.has(track.id) || typeof track.name!=='string' || !Array.isArray(track.points)) throw new Error('В трекинге некорректные точки или повторяющиеся идентификаторы.');
    ids.add(track.id); const points=new Map();
    for (const point of track.points) {
      if (!Number.isSafeInteger(point.frame) || point.frame<body.frame_start || point.frame>body.frame_end || !Number.isFinite(point.x) || !Number.isFinite(point.y) || point.x<0 || point.x>1 || point.y<0 || point.y>1 || points.has(point.frame)) throw new Error('Точки должны содержать уникальный кадр и координаты от 0 до 1.');
      points.set(point.frame,point);
    }
    return {id:track.id,name:track.name,points,selected:true};
  });
}
function showTracks(nextTracks) {
  const list=$('tracking-tracks'); list.replaceChildren(); tracks=nextTracks;
  for (const track of tracks) {
    const row=document.createElement('label'), check=document.createElement('input'), name=document.createElement('span'), status=document.createElement('small');
    check.type='checkbox'; check.checked=true; name.textContent=track.name;
    check.onchange=()=>{ track.selected=check.checked; draw(); };
    row.append(check,name,status); list.append(row); track.row=row; track.status=status; track.check=check;
  }
}
async function chooseTracking(next,nextSource) {
  if (nextSource!==undefined) { studioSource=nextSource; if (!previewOverride) chooseSource(nextSource); }
  // Restore may repeat the current selection while its JSON is still loading.
  // Keep that request alive instead of cancelling an explicit manual import.
  if (next?.id && loading && pendingAssetId===next.id) { syncButtons(); return; }
  const current=++revision; controller?.abort(); controller=null; pendingAssetId=null; error();
  if (!next) {
    loading=false; data=null; asset=null; showTracks([]); video.pause();
    $('tracking-name').textContent='Трекинг не загружен'; $('tracking-summary').textContent='Дополнительный просмотр';
    $('tracking-empty').hidden=!!source; $('tracking-offset').value='0'; updateAlignment(); draw(); syncButtons(); return;
  }
  if (next.role!=='tracking' || !next.id || !localUrl(next.url)) { loading=false; syncButtons(); error('Некорректный материал трекинга.'); return; }
  if (data && asset?.id===next.id) { loading=false; draw(videoReady?videoFrame():frame); syncButtons(); return; }
  // A newly selected asset must not leave the previous asset's tracks visible
  // if reading the new JSON fails. The server already validated its upload.
  data=null; asset=next; showTracks([]); video.pause(); updateAlignment(); draw();
  $('tracking-name').textContent=next.name || 'Трекинг Blender'; $('tracking-summary').textContent='Читаем точки…';
  loading=true; pendingAssetId=next.id; syncButtons(); controller=new AbortController();
  try {
    const response=await fetch(localUrl(next.url),{cache:'no-store',signal:controller.signal});
    if (!response.ok) throw new Error('Не удалось прочитать файл трекинга.');
    const body=await response.json(), parsed=parseTracks(body);
    if (current!==revision || closed) return;
    data=body; asset=next; showTracks(parsed); video.pause(); panel.open=true; $('tracking-offset').value='0';
    $('tracking-name').textContent=next.name || 'Трекинг Blender'; $('tracking-summary').textContent=`${tracks.length} точек · ${body.frame_start}–${body.frame_end}`;
    $('tracking-frame').min=String(body.frame_start); $('tracking-frame').max=String(body.frame_end);
    updateAlignment(); frame=source && videoReady?videoFrame():body.frame_start;
    $('tracking-empty').hidden=true; draw(); followFrames();
  } catch(e) { if (current===revision && e.name!=='AbortError') { error(e.message); $('tracking-summary').textContent='Не удалось прочитать точки'; } }
  finally { if (current===revision) { loading=false; pendingAssetId=null; syncButtons(); } }
}
function seek(next) {
  if (!data) return;
  next=Math.max(data.frame_start,Math.min(data.frame_end,Math.round(next)));
  if (source && videoReady && !videoError) {
    const time=(next-firstVideoFrame())/playbackFps();
    if (time<0 || (Number.isFinite(video.duration) && time>=video.duration)) { error('Этому кадру трекинга не соответствует кадр выбранного видео. Проверьте исходник и смещение.'); draw(); return; }
    error(); video.pause(); video.currentTime=time;
  }
  draw(next);
}
window.addEventListener('vfx-tracking-input',event=>chooseTracking(event.detail?.asset || null,event.detail?.source));
window.addEventListener('vfx-tracking-source',event=>{ studioSource=event.detail?.source || null; if (!previewOverride) chooseSource(studioSource); else syncButtons(); });
$('tracking-pick').onclick=()=>$('tracking-file').click();
$('tracking-video-pick').onclick=()=>$('tracking-video-file').click();
$('tracking-current').onclick=()=>chooseSource(studioSource);
$('tracking-clear').onclick=()=>{ chooseTracking(null); window.dispatchEvent(new CustomEvent('vfx-tracking-selected',{detail:{asset:null}})); };
async function upload(event,role) {
  const file=event.target.files?.[0]; if (!file || busy) return;
  busy=true; syncButtons(); error();
  try {
    const body=new FormData(); body.append('role',role); body.append('file',file);
    const item=await request('/assets',{method:'POST',body});
    if (closed) return;
    if (role==='tracking') {
      if (item?.role!=='tracking' || !item.id || !localUrl(item.url)) throw new Error('Сервер вернул некорректный материал трекинга.');
      // Commit the server-validated selection before the JSON GET can yield to
      // project restoration. A later selection may then supersede this GET.
      window.dispatchEvent(new CustomEvent('vfx-tracking-selected',{detail:{asset:item}}));
      await chooseTracking(item);
    }
    else { panel.open=true; chooseSource(item,true); }
  } catch(e) { error(e.message); }
  finally { busy=false; event.target.value=''; syncButtons(); }
}
$('tracking-file').onchange=event=>upload(event,'tracking');
$('tracking-video-file').onchange=event=>upload(event,'editor_source');
$('tracking-play').onclick=()=>{ if (!video.paused) video.pause(); else video.play().catch(()=>error('Не удалось воспроизвести видео. Попробуйте MP4 H.264.')); };
$('tracking-frame').oninput=()=>seek(Number($('tracking-frame').value));
$('tracking-prev').onclick=()=>seek(frame-1); $('tracking-next').onclick=()=>seek(frame+1);
for (const id of ['tracking-visible','tracking-labels','tracking-size','tracking-color','tracking-trail']) $(id).addEventListener('input',()=>draw());
$('tracking-offset').oninput=()=>{ updateAlignment(); draw(videoReady?videoFrame():data?.frame_start || 0); };
for (const [id,value] of [['tracking-all',true],['tracking-none',false]]) $(id).onclick=()=>{ for (const track of tracks) track.selected=track.check.checked=value; draw(); };
video.onloadedmetadata=()=>{ videoReady=video.videoWidth>0 && video.videoHeight>0; videoError=false; updateAlignment(); draw(data?videoFrame():0); syncButtons(); followFrames(); };
video.onseeked=()=>draw(data?videoFrame():0);
video.onseeking=()=>draw();
video.ontimeupdate=()=>{ if (!video.requestVideoFrameCallback) draw(data?videoFrame():0); };
video.onplay=()=>{ if (!panel.open || !pageVisible) video.pause(); else followFrames(); syncButtons(); }; video.onpause=syncButtons; video.onended=syncButtons;
video.onerror=()=>{ if (!source) return; videoError=true; videoReady=false; video.hidden=true; updateAlignment(); draw(); syncButtons(); };
panel.addEventListener('toggle',()=>{ if (!panel.open) video.pause(); draw(); });
document.addEventListener('visibilitychange',()=>{ if (document.hidden) video.pause(); });
window.addEventListener('vfx-page-changed',event=>{
  pageVisible=event.detail?.page==='tracking';
  if (pageVisible) { panel.open=true; draw(videoReady?videoFrame():frame); followFrames(); }
  else {
    video.pause();
    if (frameCallback!==null && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameCallback);
    frameCallback=null;
  }
});
window.addEventListener('resize',()=>draw());
const observer=typeof ResizeObserver==='function'?new ResizeObserver(()=>draw()):null; observer?.observe($('tracking-preview'));
window.addEventListener('pagehide',()=>{ closed=true; ++revision; controller?.abort(); observer?.disconnect(); clearVideo(); });
syncButtons(); draw();
window.dispatchEvent(new CustomEvent('vfx-request-tracking-source',{detail:{}}));
})();
