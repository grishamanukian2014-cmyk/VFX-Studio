'use strict';
// Execute the shipped client against a small DOM and HTTP responses. These tests
// check browser state and requests; they do not simulate inference or checkpoints.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {fromFile} = require('../web/sizing.js');

class Target {
  constructor() { this.listeners = new Map(); }
  addEventListener(type, callback) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(callback);
  }
  dispatchEvent(event) {
    event.target ||= this;
    for (const callback of this.listeners.get(event.type) || []) callback(event);
    return true;
  }
}
class Element extends Target {
  constructor(tag = 'div', id = '') {
    super(); this.tagName = tag.toUpperCase(); this.id = id;
    this.value = ''; this.textContent = ''; this.checked = false; this.hidden = false;
    this.disabled = false; this.max = '1920'; this.options = []; this.children = [];
    this.dataset = {}; this.style = {}; this.attributes = new Map(); this.selectors = new Map();
    this.classList = {toggle() {}, add() {}, remove() {}}; this.scrollCalls = 0;
  }
  querySelector(selector) {
    if (!this.selectors.has(selector)) this.selectors.set(selector, new Element());
    return this.selectors.get(selector);
  }
  replaceChildren(...children) { this.children = [...children]; this.options = [...children]; }
  append(...children) { this.children.push(...children); this.options.push(...children); }
  setAttribute(name, value) { this.attributes.set(name, String(value)); this[name] = value; }
  getAttribute(name) { return this.attributes.get(name) ?? this[name] ?? null; }
  removeAttribute(name) { this.attributes.delete(name); delete this[name]; }
  scrollIntoView() { this.scrollCalls++; }
  focus() {}
  pause() {}
  load() {}
}
class CustomEvent { constructor(type, options = {}) { this.type = type; this.detail = options.detail; } }
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return {promise, resolve}; };
const response = value => ({ok: true, json: async () => structuredClone(value)});
const failure = detail => ({ok: false, status: 409, json: async () => ({detail})});
async function settle() { for (let n = 0; n < 10; n++) await new Promise(resolve => setImmediate(resolve)); }
function asset(number, role) {
  const id = number.toString(16).padStart(32, '0');
  return {id, role, name: role+'-'+number, width:64, height:48, frames:12, fps:24,
    duration:.5, thumbnail:'/api/v1/assets/'+id+'/thumbnail'};
}
const source = asset(1, 'source'), reference = asset(2, 'reference');
const backend = {id:'native', name:'Native', default:true, ready:true, source:true,
  dimension_multiple:16, controls:['depth','edges'], model_bytes:1, files_ready:true,
  runtime_ready:true, successful_run:true, options:{dtype:['fp16']}};
const interrupted = overrides => ({id:'saved-job', status:'failed', stage:'Генерация прервана',
  error:'Прежняя ошибка', prompt:'Historical saved prompt', seed:741, created:1,
  can_resume:true, resume_kind:'chunks', saved_frames:12, saved_chunks:1,
  saved_steps:0, total_chunks:3, resume_error:null, ...overrides});

async function studio(jobs = [interrupted()], offloadTest = null) {
  const elements = new Map(), selectors = new Map(), calls = [], intervals = [], navigations = [];
  const element = id => { if (!elements.has(id)) elements.set(id, new Element('div', id)); return elements.get(id); };
  const document = new Target();
  document.getElementById = element;
  document.querySelector = selector => {
    if (!selectors.has(selector)) selectors.set(selector, new Element());
    return selectors.get(selector);
  };
  document.querySelectorAll = selector => selector === '[data-mode]' ? ['source','depth','edges'].map(mode => {
    const node = document.querySelector('mode-'+mode); node.dataset.mode = mode; return node;
  }) : [];
  document.createElement = tag => new Element(tag);
  for (const [id, value] of Object.entries({width:64,height:48,frames:12,fps:24,steps:30,guidance:5,
    seed:99,dtype:'fp16',prompt:'Fresh project prompt',negative_prompt:'Fresh negative', 'edge-frame':0})) element(id).value = String(value);
  element('auto-size').checked = element('match-source').checked = element('black_generates').checked = true;
  element('resume-generation').hidden = element('resume-hint').hidden = true;
  const saved = {version:2, mode:'source', auto_size:true, media:{source,reference},
    settings:{prompt:'Fresh project prompt',negative_prompt:'Fresh negative',backend:'native',width:64,height:48,
      frames:12,fps:24,steps:30,guidance:5,seed:99,black_generates:true,match_source:true,options:{dtype:'fp16'}}};
  if (offloadTest && typeof offloadTest.saved === 'boolean') saved.settings.options.cpu_offload = offloadTest.saved;
  const storage = new Map([['vfx-project',JSON.stringify(saved)]]);
  const window = new Target(); window.VFXSizing = {fromFile};
  window.addEventListener('vfx-navigate', event => navigations.push(event.detail.page));
  const control = {resume:null, submit:null, upload:null, details:new Map()};
  const metadata = new Map([source,reference].map(item => [item.id,item]));
  const context = {document,window,location:{search:'',hash:'#/history',pathname:'/'},history:{replaceState() {}},
    localStorage:{getItem:key=>storage.get(key)??null,setItem:(key,value)=>storage.set(key,value)},
    Option:class {constructor(text,value) {this.text=text;this.value=value;}},CustomEvent,URL,URLSearchParams,Blob,
    FormData:class {append() {}},console,setTimeout() {},clearTimeout() {},
    setInterval(callback,delay) {intervals.push({callback,delay});},
    async fetch(url,options = {}) {
      calls.push({url,options});
      if (url === '/api/v1/backends') return response([offloadTest?.supported ?
        {...backend,options:{...backend.options,cpu_offload:{type:'boolean',default:true}}} : backend]);
      if (url === '/api/v1/jobs' && options.method === 'POST') return control.submit.promise;
      if (url === '/api/v1/jobs') return response(jobs);
      const resumed = /^\/api\/v1\/jobs\/([^/]+)\/resume$/.exec(url);
      if (resumed) {
        if (control.resume) return control.resume.promise;
        const job = jobs.find(job => job.id === decodeURIComponent(resumed[1]));
        Object.assign(job,{status:'queued',stage:'Продолжение в очереди',error:null,can_resume:false});
        return response(job);
      }
      const detail = /^\/api\/v1\/jobs\/([^/]+)$/.exec(url);
      if (detail) {
        if (control.details.has(detail[1])) return control.details.get(detail[1]).promise;
        return response(jobs.find(job=>job.id===detail[1]));
      }
      if (url === '/api/v1/assets' && options.method === 'POST') return control.upload.promise;
      const asset = /\/assets\/([a-f0-9]{32})\/metadata$/.exec(url);
      if (asset && metadata.has(asset[1])) return response(metadata.get(asset[1]));
      throw new Error('Unexpected fetch: '+url);
    }};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../web/client.js'),'utf8'),context,{filename:'client.js'});
  await settle();
  return {element,jobs,control,calls,navigations,
    project:()=>JSON.parse(storage.get('vfx-project')),
    rows:()=>element('history-list').children,
    resumeCalls:()=>calls.filter(call=>call.url.endsWith('/resume')),
    deliver:item=>window.dispatchEvent(new CustomEvent('vfx-blender-asset',{detail:{asset:item,prompt:'Future Blender prompt'}})),
    async open(index = 0) {await element('history-list').children[index].children[0].onclick();await settle();},
    async poll() {await intervals.find(item=>item.delay===1500).callback();await settle();}};
}
function hasNestedButton(node, insideButton = false) {
  if (insideButton && node.tagName === 'BUTTON') return true;
  return node.children.some(child=>hasNestedButton(child,insideButton || node.tagName === 'BUTTON'));
}

async function main() {
  {
    const app = await studio([], {supported:true});
    assert.equal(app.element('cpu_offload').checked, true, 'Offload defaults on for legacy projects');
    assert.equal(app.element('cpu_offload').disabled, false);
    assert.equal(app.project().settings.options.cpu_offload, true);
    assert.equal(app.element('cpu-offload-warning').hidden, true);
    app.element('cpu_offload').checked = false;
    app.element('cpu_offload').dispatchEvent({type:'change'});
    assert.equal(app.element('cpu-offload-warning').hidden, false, 'Off disables with a visible warning');
    assert.equal(app.project().settings.options.cpu_offload, false);
    const submitted = deferred(); app.control.submit = submitted;
    const generating = app.element('generate').onclick(); await settle();
    const call = app.calls.find(call => call.url === '/api/v1/jobs' && call.options.method === 'POST');
    assert.equal(JSON.parse(call.options.body).options.cpu_offload, false, 'False reaches native request unchanged');
    submitted.resolve(failure('No inference performed by UI fixture')); await generating;
    const restored = await studio([], {supported:true,saved:false});
    assert.equal(restored.element('cpu_offload').checked, false);
    assert.equal(restored.element('cpu-offload-warning').hidden, false);
    const unsupported = await studio([]);
    assert.equal(unsupported.element('cpu_offload').disabled, true);
    assert.equal(unsupported.element('cpu-offload-warning').hidden, true);
    assert.equal('cpu_offload' in unsupported.project().settings.options, false);
  }
  {
    const html = fs.readFileSync(path.join(__dirname,'../web/index.html'),'utf8');
    assert.match(html,/<button\b[^>]*id="resume-generation"[^>]*hidden/,'Viewer control starts hidden');
    assert.match(html,/<p\b[^>]*id="resume-hint"[^>]*hidden/,'Resume explanation starts hidden');
    const app = await studio([interrupted(),interrupted({id:'another-job',status:'cancelled'})]);
    const row = app.rows()[0];
    assert.equal(row.tagName,'DIV'); assert.equal(row.children[0].tagName,'BUTTON');
    assert.equal(row.children[1].tagName,'BUTTON'); assert.equal(hasNestedButton(row),false,'History actions must be sibling buttons');
    assert.match(row.children[1].textContent,/Продолжить/);
    await app.open();
    assert.equal(app.element('resume-generation').hidden,false);
    assert.match(app.element('resume-hint').textContent,/12 кадров · 1 \/ 3 частей/);
    assert.match(app.element('resume-hint').textContent,/Незавершённая часть будет рассчитана заново/);
    const before = app.project(), pending = deferred(); app.control.resume = pending;
    const continuing = app.element('resume-generation').onclick(); await settle();
    assert.equal(app.element('generate').disabled,true); assert.equal(app.element('resume-generation').disabled,true);
    assert.equal(row.children[1].disabled,true);
    await row.children[1].onclick(); await app.element('resume-generation').onclick();
    assert.equal(app.resumeCalls().length,1,'Repeated clicks cannot submit duplicate resumptions');
    assert.equal(app.resumeCalls()[0].url,'/api/v1/jobs/saved-job/resume');
    assert.equal(app.resumeCalls()[0].options.method,'POST');
    assert.equal(app.resumeCalls()[0].options.body,undefined,'Resume sends no current form settings');
    assert.equal(app.navigations.at(-1),'studio');
    app.deliver(asset(3,'source'));
    assert.deepEqual(app.project(),before,'A pending resume must defer Blender imports and preserve fresh project settings');
    await app.element('project-file').onchange({target:{files:[{size:50,text:async()=>JSON.stringify({...before,settings:{prompt:'Must wait'}})}]}});
    assert.deepEqual(app.project(),before,'Project restoration cannot run over a pending resume');
    Object.assign(app.jobs[0],{status:'queued',stage:'Продолжение в очереди',error:null,can_resume:false});
    pending.resolve(response(app.jobs[0])); await continuing; await settle();
    assert.equal(app.element('job-stage').textContent,'Продолжение в очереди');
    assert.equal(app.element('job-overlay').hidden,false); assert.equal(app.element('resume-generation').hidden,true);
    assert.deepEqual(app.project(),before,'Queued resumption must preserve the separate current project');
    assert.equal(app.rows()[1].children[1].disabled,true,'Other interrupted tasks remain disabled during active generation');
    app.jobs[0].status='running'; app.jobs[0].stage='Продолжаем часть 2'; await app.poll();
    assert.equal(app.element('job-stage').textContent,'Продолжаем часть 2');
    assert.equal(app.calls.at(-1).url,'/api/v1/jobs/saved-job','Polling follows the original resumed job ID');
    Object.assign(app.jobs[0],{status:'completed',stage:'Готово',result_url:'/api/v1/jobs/saved-job/result'}); await app.poll();
    assert.equal(app.element('output').src,'/api/v1/jobs/saved-job/result');
    assert.equal(app.project().media.source.id,asset(3,'source').id,'Deferred Blender import applies after the resumed task finishes');
    assert.equal(app.project().settings.prompt,'Future Blender prompt');
  }
  {
    const app = await studio([interrupted({resume_kind:'restart',saved_frames:0,saved_chunks:0})]);
    await app.open(); const before = app.project();
    assert.equal(app.element('resume-generation').textContent,'Повторить с начала');
    assert.match(app.element('resume-hint').textContent,/прежние seed, параметры и материалы/);
    const pending = deferred(); app.control.resume=pending;
    const continuing=app.rows()[0].children[1].onclick(); await settle();
    pending.resolve(failure('GPU занят другой задачей')); await continuing;
    assert.equal(app.element('job-stage').textContent,'Генерация прервана','A failed POST preserves the old job display');
    assert.equal(app.element('job-overlay').hidden,true); assert.equal(app.element('resume-generation').hidden,false);
    assert.equal(app.element('resume-generation').disabled,false); assert.equal(app.rows()[0].children[1].disabled,false);
    assert.equal(app.element('job-error').textContent,'GPU занят другой задачей');
    assert.deepEqual(app.project(),before,'HTTP failure must not overwrite current materials or parameters');
    app.control.resume=null; await app.element('resume-generation').onclick(); await settle();
    assert.equal(app.resumeCalls().length,2,'The same task can be retried after a rejected POST');
    assert.equal(app.element('job-overlay').hidden,false); assert.deepEqual(app.project(),before);
  }
  {
    const app = await studio([interrupted({status:'cancelled',resume_kind:'steps',saved_frames:0,saved_chunks:0,saved_steps:7})]);
    await app.open();
    assert.equal(app.element('resume-generation').textContent,'Продолжить генерацию');
    assert.match(app.element('resume-hint').textContent,/7 шагов.*с сохранённого шага/);
    assert.doesNotMatch(app.element('resume-hint').textContent,/часть будет рассчитана заново/);
  }
  {
    const app = await studio([interrupted({can_resume:false,resume_kind:null,resume_error:'Сохранённый исходник недоступен'})]);
    assert.equal(app.rows()[0].children.length,1,'Unavailable snapshots must not expose a false resume action');
    await app.open();
    assert.equal(app.element('resume-generation').hidden,true);
    assert.match(app.element('resume-hint').textContent,/Продолжение недоступно: Сохранённый исходник недоступен/);
    await app.element('resume-generation').onclick(); assert.equal(app.resumeCalls().length,0);
    const old = await studio([{id:'old-job',status:'failed',prompt:'Legacy job',stage:'Ошибка',created:1}]);
    await old.open(); assert.equal(old.element('resume-generation').hidden,true); assert.equal(old.element('resume-hint').hidden,true);
    const completed = await studio([interrupted({status:'completed',result_url:'/result'})]);
    assert.equal(completed.rows()[0].children.length,1); await completed.open();
    assert.equal(completed.element('resume-generation').hidden,true); assert.equal(completed.element('resume-hint').hidden,true);
  }
  {
    const app=await studio(); await app.open();
    const upload=deferred(); app.control.upload=upload;
    app.element('file-source').dispatchEvent({type:'change',target:{files:[{name:'next.mp4'}]}}); await settle();
    assert.equal(app.element('resume-generation').disabled,true); assert.equal(app.rows()[0].children[1].disabled,true);
    await app.element('resume-generation').onclick(); assert.equal(app.resumeCalls().length,0,'An upload owns the operation until it finishes');
    upload.resolve(response(asset(4,'source'))); await settle(); assert.equal(app.element('resume-generation').disabled,false);
    const submit=deferred(); app.control.submit=submit;
    const generating=app.element('generate').onclick(); await settle();
    assert.equal(app.element('resume-generation').disabled,true);
    await app.rows()[0].children[1].onclick(); assert.equal(app.resumeCalls().length,0,'A generation submission blocks resumption');
    submit.resolve(failure('Submission unavailable')); await generating;
    assert.equal(app.element('resume-generation').disabled,false);
  }
  {
    const app=await studio(), pendingDetail=deferred(); app.control.details.set('saved-job',pendingDetail);
    const opening=app.rows()[0].children[0].onclick(); await settle();
    const stale=structuredClone(app.jobs[0]);
    await app.rows()[0].children[1].onclick(); await settle();
    pendingDetail.resolve(response(stale)); await opening;
    assert.equal(app.element('job-overlay').hidden,false,'An older history GET must not hide a successfully queued resumption');
    assert.equal(app.element('job-stage').textContent,'Продолжение в очереди');
  }
  console.log('Resume UI integration: saved jobs, sibling history actions, polling, operation guards, Blender deferral, failure retry and project isolation passed.');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
