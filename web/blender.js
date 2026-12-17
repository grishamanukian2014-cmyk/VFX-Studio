(() => {
'use strict';
const $=id=>document.getElementById(id), endpoint='/api/v1/integrations/blender';
const labels={disconnected:'Нет живой связи',live:'Живой просмотр',rendering:'Рендер Blender',uploading:'Импорт материала',completed:'Материал готов',stopped:'Просмотр остановлен',error:'Ошибка Blender'};
const activeStates=new Set(['live','rendering','uploading']);
let state=null, timer=null, polling=false, repeat=false, paused=false, visible=true, closed=false;
let failures=0, loadedImage='', objectUrl=null, pendingUrl=null, deliveredAsset='', deliveredRevision=0, controller=null;
const blenderPage=document.querySelector?.('[data-page="blender"]');
let pageVisible=!blenderPage || !blenderPage.hidden;
function localUrl(value) {
  if (typeof value!=='string' || !value) return null;
  try { const url=new URL(value,location.href); return url.origin===location.origin && ['http:','https:'].includes(url.protocol)?url.href:null; }
  catch { return null; }
}
function previewError(message='') { $('blender-preview-error').textContent=message; $('blender-preview-error').hidden=!message; }
function importAsset(manual=false,asset=state?.asset,prompt=state?.prompt) {
  if (!asset?.id || !localUrl(asset.url)) return false;
  window.dispatchEvent(new CustomEvent('vfx-blender-asset',{detail:{asset,prompt:typeof prompt==='string'?prompt:'',manual}}));
  return true;
}
function display(next) {
  state=next;
  const status=Object.hasOwn(labels,next.status)?next.status:'disconnected';
  $('blender-state').dataset.status=status; $('blender-state-label').textContent=labels[status];
  $('blender-scene').textContent=next.scene || 'Сцена не подключена';
  const frame=Number(next.frame), first=Number(next.frame_start), last=Number(next.frame_end);
  const hasFrame=next.frame!==null && next.frame!==undefined && Number.isFinite(frame);
  const hasRange=next.frame_start!==null && next.frame_end!==null && Number.isFinite(first) && Number.isFinite(last) && last>=first;
  $('blender-frame').textContent=next.id && hasFrame?`Кадр ${frame}${hasRange?` · ${first}–${last}`:''}`:'—';
  const progress=hasFrame && hasRange?Math.max(0,Math.min(100,(frame-first+1)/(last-first+1)*100)):0;
  $('blender-progress').hidden=status!=='rendering' || !hasRange;
  $('blender-progress').setAttribute('aria-valuenow',String(Math.round(progress)));
  $('blender-progress-bar').style.width=`${progress}%`;
  $('blender-message').textContent=next.message || (status==='disconnected'?'Включите живой просмотр в панели N → VFX Studio в Blender.':status==='live'?'Изменения сцены показываются по мере поступления кадров из Blender.':'Готовый материал будет автоматически добавлен в студию.');
  $('blender-pause').hidden=!next.image_url && !objectUrl;
  $('blender-pause').textContent=paused?'Возобновить просмотр':'Приостановить просмотр';
  $('blender-use').hidden=!next.asset?.id || !localUrl(next.asset.url);
  $('blender-use').textContent=next.asset?.role==='tracking'?'Открыть трекинг →':'В генерацию →';
  $('blender-preview-caption').textContent=paused?'Просмотр приостановлен':status==='disconnected' || status==='stopped'?'Последний полученный кадр':next.kind==='render'?'Кадр рендера Blender':'Предпросмотр сцены Blender';
  const key=next.asset?.id?`${next.id}:${next.asset_revision}:${next.asset.id}`:'';
  if (Array.isArray(next.deliveries)) {
    const deliveries=next.deliveries.filter(item=>Number.isSafeInteger(item?.revision) && item.revision>0).sort((a,b)=>a.revision-b.revision);
    for (const item of deliveries) {
      if (item.revision>deliveredRevision && importAsset(false,item.asset,item.prompt)) deliveredRevision=item.revision;
    }
    if (key) deliveredAsset=key;
  } else if (key && key!==deliveredAsset && ! $('blender-use').hidden) { deliveredAsset=key; importAsset(); }
}
async function image(url) {
  const source=localUrl(url);
  if (!source || source===loadedImage || paused || !visible || !pageVisible || document.hidden) return;
  const response=await fetch(source,{cache:'no-store',signal:controller.signal});
  if (!response.ok) throw new Error('Не удалось получить кадр Blender. Ожидаем следующий.');
  const blob=await response.blob();
  if (!blob.type.startsWith('image/')) throw new Error('Blender прислал неподдерживаемый формат предпросмотра.');
  if (closed || paused || !visible || !pageVisible || document.hidden) return;
  if (pendingUrl) URL.revokeObjectURL(pendingUrl);
  pendingUrl=URL.createObjectURL(blob);
  const current=pendingUrl, element=$('blender-image');
  element.onload=()=>{
    if (pendingUrl!==current) return;
    if (closed || paused || !pageVisible) {
      URL.revokeObjectURL(current); pendingUrl=null; element.onload=null; element.onerror=null;
      if (objectUrl && !closed) element.src=objectUrl;
      else { element.removeAttribute('src'); element.hidden=true; }
      return;
    }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl=current; pendingUrl=null; loadedImage=source;
    element.hidden=false; $('blender-empty').hidden=true; $('blender-preview').dataset.hasImage='true'; $('blender-preview-caption').hidden=false; previewError();
  };
  element.onerror=()=>{
    if (pendingUrl!==current) return;
    URL.revokeObjectURL(current); pendingUrl=null;
    if (closed) return;
    if (objectUrl) { element.onload=null; element.onerror=null; element.src=objectUrl; }
    previewError('Не удалось открыть кадр Blender. Ожидаем следующий.');
  };
  element.src=current;
}
function schedule(delay) { if (!closed) timer=setTimeout(poll,delay); }
function wake() { clearTimeout(timer); if (polling) repeat=true; else schedule(0); }
async function poll() {
  if (closed || polling) return;
  polling=true; controller=new AbortController(); const timeout=setTimeout(()=>controller.abort(),8000);
  try {
    const response=await fetch(endpoint,{cache:'no-store',signal:controller.signal});
    if (!response.ok) throw new Error('Не удалось связаться с VFX Studio. Проверьте локальный движок.');
    const data=await response.json();
    if (!data || typeof data!=='object' || Array.isArray(data)) throw new Error('Некорректный ответ движка.');
    display(data); failures=0; previewError();
    if (data.image_url) {
      try { await image(data.image_url); }
      catch(e) { if (!closed) previewError(e.name==='AbortError'?'Кадр не загрузился вовремя. Ожидаем следующий.':e.message); }
    }
  } catch(e) {
    if (!closed) {
      failures=Math.min(failures+1,4);
      $('blender-state').dataset.status='disconnected'; $('blender-state-label').textContent='Связь прервана';
      previewError(e.name==='AbortError'?'Движок не ответил вовремя. Повторяем подключение…':e.message);
    }
  } finally {
    clearTimeout(timeout); polling=false; controller=null;
    const delay=failures?Math.min(15000,2000*2**(failures-1)):document.hidden?5000:pageVisible && activeStates.has(state?.status)?500:3000;
    schedule(repeat?0:delay); repeat=false;
  }
}
$('blender-refresh').onclick=wake;
$('blender-use').onclick=()=>importAsset(true);
$('blender-pause').onclick=()=>{ paused=!paused; if (state) display(state); if (!paused) wake(); };
document.addEventListener('visibilitychange',()=>{ if (!document.hidden) wake(); });
window.addEventListener('vfx-page-changed',event=>{
  pageVisible=event.detail?.page==='blender';
  if (pageVisible) wake();
});
if ('IntersectionObserver' in window) {
  new IntersectionObserver(entries=>{ visible=entries[0].isIntersecting; if (visible) wake(); }).observe($('blender-preview'));
}
window.addEventListener('pagehide',()=>{
  closed=true; clearTimeout(timer); controller?.abort();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  if (pendingUrl) URL.revokeObjectURL(pendingUrl);
});
schedule(0);
})();
