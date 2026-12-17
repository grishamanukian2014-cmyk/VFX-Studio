(() => {
'use strict';
const $=id=>document.getElementById(id), api='/api/v1';
const keys=['start','end','speed','fps','long_side','rotation','crop_left','crop_right','crop_top','crop_bottom','volume','crf'];
let input=null, info=null, active=null, result=null, busy=false, loading=false, rangePlaying=false;
async function request(path,options={}) {
  const response=await fetch(api+path,options), data=await response.json();
  if (!response.ok) throw new Error(Array.isArray(data.detail)?data.detail.map(e=>e.msg).join('\n'):data.detail || 'Ошибка редактора');
  return data;
}
const post=(path,body)=>request(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
function error(text='') { $('edit-error').textContent=text; $('edit-error').hidden=!text; }
function show() {
  window.dispatchEvent(new CustomEvent('vfx-navigate',{detail:{page:'editor'}}));
}
window.addEventListener('vfx-open-editor',show);
function settings() {
  const s={}; for (const key of keys) s[key]=key==='end' && !$('edit-end').value.trim()?null:Number($('edit-'+key).value);
  s.volume/=100; s.flip=$('edit-flip').checked; s.mute=$('edit-mute').checked; return s;
}
function sync() {
  const disabled=!!active || busy || loading;
  $('edit-export').disabled=!info || disabled; $('edit-fields').disabled=disabled;
  $('edit-pick').disabled=$('edit-from-studio').disabled=disabled;
  $('edit-file').disabled=disabled;
  $('edit-continue').disabled=disabled;
  ['edit-mark-in','edit-mark-out','edit-play-range'].forEach(id=>$(id).disabled=!info || disabled);
  if (!info) { $('edit-summary').textContent=''; return; }
  const s=settings(), end=Math.min(s.end??info.duration,info.duration), seconds=(end-s.start)/s.speed;
  $('edit-summary').textContent=seconds>0?`Ожидаемая длительность: ${seconds.toFixed(2)} с · ${s.fps || Number(info.fps.toFixed(4))} FPS`:'Проверьте начало и конец фрагмента.';
}
function reset() {
  for (const key of keys) $('edit-'+key).value=({end:'',speed:1,volume:100,crf:18})[key]??0;
  $('edit-flip').checked=$('edit-mute').checked=false; sync();
}
async function choose(descriptor) {
  show(); if (active || busy || loading) { error('Дождитесь текущего экспорта или импорта.'); return; }
  if (!descriptor) { error('В студии нет исходного видео. Нажмите «Открыть видео».'); return; }
  loading=true; sync(); error();
  try {
    const next=descriptor.generation?{generation:descriptor.generation}:{source:descriptor.id};
    const data=await post('/edit-info',next);
    input=next; info=data; result=null; rangePlaying=false;
    $('edit-result').hidden=true; $('edit-result-video').pause(); $('edit-result-video').removeAttribute('src'); $('edit-result-video').load();
    $('edit-video').src=data.url; $('edit-video').hidden=false; $('edit-empty').hidden=true; $('edit-play-error').hidden=true;
    $('edit-source-name').textContent=`${data.name} · ${data.width} × ${data.height} · ${data.duration.toFixed(2)} с`;
    reset();
  } catch(e) { error(e.message); }
  finally { loading=false; sync(); }
}
window.addEventListener('vfx-editor-input',event=>choose(event.detail));
$('edit-from-studio').onclick=()=>window.dispatchEvent(new Event('vfx-request-editor-source'));
$('edit-pick').onclick=()=>$('edit-file').click();
$('edit-file').onchange=async event=>{
  const file=event.target.files[0]; if (!file || active || loading || busy) return;
  loading=true; sync(); error(); let item;
  try { const body=new FormData(); body.append('role','editor_source'); body.append('file',file); item=await request('/assets',{method:'POST',body}); }
  catch(e) { error(e.message); }
  finally { loading=false; event.target.value=''; sync(); }
  if (item) await choose(item);
};
$('edit-video').onerror=()=>{ $('edit-play-error').hidden=false; };
$('edit-mark-in').onclick=()=>{ $('edit-start').value=$('edit-video').currentTime.toFixed(3); sync(); };
$('edit-mark-out').onclick=()=>{ $('edit-end').value=$('edit-video').currentTime.toFixed(3); sync(); };
$('edit-play-range').onclick=()=>{
  if (!info) return;
  const s=settings(); if (s.start>=Math.min(s.end??info.duration,info.duration)) { error('Конец должен быть позже начала.'); return; }
  $('edit-video').currentTime=s.start; $('edit-video').playbackRate=s.speed; rangePlaying=true;
  $('edit-video').play().catch(()=>{rangePlaying=false; error('Не удалось воспроизвести исходник в браузере.');});
};
$('edit-video').ontimeupdate=()=>{
  if (rangePlaying && $('edit-video').currentTime>=(settings().end??info?.duration)) { $('edit-video').pause(); rangePlaying=false; }
};
$('edit-reset').onclick=reset;
$('edit-fields').addEventListener('input',sync);
function showResult(job) {
  if (!job.asset) return;
  result=job.asset; $('edit-result').hidden=false;
  if ($('edit-result-video').getAttribute('src')!==result.url) $('edit-result-video').src=result.url;
  $('edit-download').href=result.url;
}
function display(job) {
  const running=['queued','running'].includes(job.status);
  active=running?job.id:null;
  $('edit-progress').hidden=!running;
  $('edit-progress-bar').style.width=`${Math.round((job.progress || 0)*100)}%`;
  $('edit-stage').textContent=`Экспорт: ${Math.round((job.progress || 0)*100)}%`;
  if (job.status==='completed') { showResult(job); error(); }
  else if (job.status==='failed') error(job.error || 'Экспорт не удался.');
  else if (job.status==='cancelled') error('Экспорт отменён. Исходник сохранён.');
  sync();
}
$('edit-export').onclick=async()=>{
  if (!input || active || busy) return;
  busy=true; sync(); error();
  try { const job=await post('/edit-jobs',{...input,settings:settings()}); $('edit-result').hidden=true; display(job); await history(); }
  catch(e) { error(e.message); }
  finally { busy=false; sync(); }
};
$('edit-cancel').onclick=async()=>{ if (active) try { display(await post('/edit-jobs/'+active+'/cancel',{})); } catch(e) { error(e.message); } };
$('edit-use').onclick=()=>{ if (result) window.dispatchEvent(new CustomEvent('vfx-use-edited',{detail:result})); };
$('edit-continue').onclick=()=>{ if (result) choose(result); };
async function history() {
  const jobs=await request('/edit-jobs'), container=$('edit-history'); container.replaceChildren();
  if (!jobs.length) container.textContent='Экспортов пока нет.';
  for (const job of jobs) {
    const button=document.createElement('button'), label=document.createElement('span'), detail=document.createElement('small');
    label.textContent=job.name; detail.textContent=({completed:'Готово',failed:'Ошибка',cancelled:'Отменено',queued:'В очереди',running:'Экспорт'})[job.status];
    button.append(label,detail); button.onclick=()=>{ if (!active || active===job.id) { display(job); show(); } }; container.append(button);
  }
  const running=jobs.find(j=>['queued','running'].includes(j.status)); if (running) display(running);
}
async function poll() {
  if (!active) return;
  try { display(await request('/edit-jobs/'+active)); if (!active) await history(); }
  catch(e) { error(e.message); }
}
sync(); history().catch(e=>error(e.message)); setInterval(poll,750);
if (location.hash==='#video-editor') show();
})();
