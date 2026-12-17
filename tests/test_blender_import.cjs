/* Executes the shipped client in a minimal DOM and checks observable project state.
 * No private functions are exported or rewritten for these integration checks. */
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
  constructor(id = '') {
    super(); this.id = id; this.value = ''; this.textContent = ''; this.checked = false;
    this.max = '1920'; this.options = []; this.dataset = {}; this.style = {}; this.children = new Map();
    this.classList = {toggle() {}, add() {}, remove() {}}; this.scrollCalls = 0;
  }
  querySelector(selector) {
    if (!this.children.has(selector)) this.children.set(selector, new Element(selector));
    return this.children.get(selector);
  }
  replaceChildren(...children) { this.options = children; }
  setAttribute(name, value) { this[name] = value; }
  getAttribute(name) { return this[name] ?? null; }
  removeAttribute(name) { delete this[name]; }
  append(...children) { this.options.push(...children); }
  scrollIntoView() { this.scrollCalls++; }
  focus() {}
  pause() {}
  load() {}
  click() { this.onclick?.({preventDefault() {}}); }
}
class TestEvent { constructor(type) { this.type = type; } }
class TestCustomEvent extends TestEvent { constructor(type, options) { super(type); this.detail = options.detail; } }

function asset(number, role, overrides = {}) {
  const id = number.toString(16).padStart(32, '0');
  return {id, role, name: `${role}-${number}`, width: 64, height: 48, frames: 12,
    fps: 24, duration: .5, thumbnail: `/api/v1/assets/${id}/thumbnail`, url: `/api/v1/assets/${id}`, ...overrides};
}
const oldSource = asset(1, 'source');
const oldMask = asset(2, 'mask');
const oldReference = asset(3, 'reference');
const backend = {id: 'native', name: 'Native', default: true, ready: true, source: true,
  source_with_controls: false, dimension_multiple: 16, controls: ['depth', 'edges'],
  model_bytes: 1, files_ready: true, runtime_ready: true, successful_run: true, options: {dtype: ['fp16']}};
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return {promise, resolve}; };
const response = value => ({ok: true, json: async () => value});
async function settle() { for (let n = 0; n < 12; n++) await new Promise(resolve => setImmediate(resolve)); }

async function studio({running = false, query = '', hash = '', linked = null, tracking = null,
  page = 'studio', withHistory = false, loadEditor = false} = {}) {
  const elements = new Map(), selectors = new Map(), intervals = [], calls = [];
  const element = id => { if (!elements.has(id)) elements.set(id, new Element(id)); return elements.get(id); };
  const document = new Target();
  document.body = {dataset:{page}};
  document.getElementById = element;
  document.querySelector = selector => {
    if (!selectors.has(selector)) selectors.set(selector, new Element(selector));
    return selectors.get(selector);
  };
  document.querySelectorAll = selector => {
    if (selector === '[data-mode]') return ['source', 'depth', 'edges'].map(mode => {
      const node = document.querySelector(`mode-${mode}`); node.dataset.mode = mode; return node;
    });
    return [];
  };
  document.createElement = tag => new Element(tag);
  for (const [id, value] of Object.entries({width:64,height:48,frames:12,fps:24,steps:30,guidance:5,seed:-1,dtype:'fp16',
    'edge-frame':0,prompt:'Original prompt'})) element(id).value = String(value);
  element('auto-size').checked = element('match-source').checked = element('black_generates').checked = true;
  const saved = {version:2, mode:'source', auto_size:true, media:{source:oldSource, mask:oldMask, reference:oldReference},tracking,
    settings:{prompt:'Original prompt', backend:'native', width:64,height:48,frames:12,fps:24,steps:30,guidance:5,seed:-1,
      black_generates:true, match_source:true,options:{dtype:'fp16'}}};
  const storage = new Map([['vfx-project', JSON.stringify(saved)]]);
  const window = new Target(); window.VFXSizing = {fromFile};
  const navigations = [];
  window.addEventListener('vfx-navigate', event => {
    navigations.push(event.detail.page); document.body.dataset.page = event.detail.page;
  });
  const job = {id:'job-1', status:running?'running':'completed', stage:'Sampling', prompt:'Original prompt', created:1,
    result_url:'/api/v1/jobs/job-1/result'};
  const control = {submit:null, upload:null, edgeJob:null, metadata:new Map()};
  const metadata = new Map([oldSource,oldMask,oldReference,...(linked?[linked]:[]),...(tracking?[tracking]:[])].map(item => [item.id,item]));
  const historyCalls = [];
  const context = {document, window, location:{search:query,hash,pathname:'/',href:'http://127.0.0.1:7866/'+query+hash},
    history:{replaceState(...args) { historyCalls.push(args); }},
    localStorage:{getItem:key=>storage.get(key)??null,setItem:(key,value)=>storage.set(key,value)},
    Option:class {constructor(text,value) {this.text=text;this.value=value;}}, Event:TestEvent, CustomEvent:TestCustomEvent,
    URL, URLSearchParams, Blob, FormData:class {append() {}}, console,
    setTimeout() {return 1;}, clearTimeout() {}, setInterval(callback,delay) {intervals.push({callback,delay});},
    async fetch(url, options = {}) {
      calls.push({url,options});
      if (url === '/api/v1/backends') return response([backend]);
      if (url === '/api/v1/jobs' && options.method === 'POST') return control.submit ? control.submit.promise : response({...job});
      if (url === '/api/v1/jobs') return response(running || withHistory?[{...job}]:[]);
      if (url === '/api/v1/jobs/job-1') return response({...job});
      if (url === '/api/v1/edge-jobs' && options.method === 'POST' && control.edgeJob) return response(control.edgeJob);
      if (url === '/api/v1/edit-jobs') return response([]);
      if (url === '/api/v1/edit-info') return response({url:job.result_url,name:'Generated video',width:64,height:48,duration:.5,fps:24});
      if (url === '/api/v1/assets' && options.method === 'POST') return control.upload.promise;
      const match = /\/assets\/([0-9a-f]{32})\/metadata$/.exec(url);
      if (match && control.metadata.has(match[1])) return control.metadata.get(match[1]);
      if (match && metadata.has(match[1])) return response(metadata.get(match[1]));
      throw new Error('Unexpected fetch: '+url);
    }};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../web/client.js'),'utf8'),context,{filename:'client.js'});
  if (loadEditor) vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../web/editor.js'),'utf8'),context,{filename:'editor.js'});
  await settle();
  return {element,document,window,job,control,calls,historyCalls,navigations,page:()=>document.body.dataset.page,
    project:()=>JSON.parse(storage.get('vfx-project')),
    deliver:(item,options={})=>window.dispatchEvent(new TestCustomEvent('vfx-blender-asset',{detail:{asset:item,...options}})),
    async complete() {job.status='completed'; await intervals.find(item=>item.delay===1500).callback(); await settle();},
    intervalCount:intervals.length};
}

async function main() {
  {
    const app = await studio(), imported = asset(10,'source',{width:270,height:480,frames:42,fps:16});
    app.deliver(imported,{prompt:'Film from Blender'});
    const project = app.project();
    assert.equal(project.media.source.id,imported.id);
    assert.equal(project.media.mask,undefined,'A new source must clear the old incompatible mask');
    assert.equal(project.media.reference.id,oldReference.id,'Source import must preserve the appearance reference');
    assert.equal(project.settings.prompt,'Film from Blender');
    assert.equal(project.settings.width,272); assert.equal(project.settings.height,480);
    assert.equal(project.settings.frames,42); assert.equal(project.settings.fps,16);
    assert.equal(app.intervalCount,3,'Import must not start duplicate engine/job polling');
    app.deliver({...imported,id:'not-an-id'}); app.deliver(asset(11,'editor_source'));
    assert.equal(app.project().media.source.id,imported.id,'Unrecognized asset events must not alter the project');
  }
  {
    const app = await studio({running:true}), imported = asset(20,'source');
    app.deliver(imported,{prompt:'Next shot'});
    assert.equal(app.project().media.source.id,oldSource.id,'Running inference owns its current inputs');
    assert.equal(app.project().settings.prompt,'Original prompt');
    await app.complete();
    assert.equal(app.project().media.source.id,imported.id,'A deferred import must apply when inference finishes');
    assert.equal(app.project().settings.prompt,'Next shot');
  }
  {
    const app = await studio(), pending = deferred(); app.control.submit = pending;
    const submission = app.element('generate').onclick(); await settle();
    app.deliver(asset(30,'source'),{prompt:'Later shot'});
    assert.equal(app.project().media.source.id,oldSource.id,'In-flight submission must defer Blender changes');
    const sent = JSON.parse(app.calls.find(call=>call.url==='/api/v1/jobs' && call.options.method==='POST').options.body);
    assert.equal(sent.inputs.source,oldSource.id); assert.equal(sent.prompt,'Original prompt');
    pending.resolve(response({...app.job,status:'queued'})); await submission;
    assert.equal(app.project().media.source.id,oldSource.id,'Queued generation must still defer changes');
    await app.complete(); assert.equal(app.project().media.source.id,asset(30,'source').id);
  }
  {
    const app = await studio(), pending = deferred(); app.control.upload = pending;
    app.element('file-source').dispatchEvent({type:'change',target:{files:[{name:'source.mp4'}]}}); await settle();
    const reference = asset(40,'reference'); app.deliver(reference);
    assert.equal(app.project().media.reference.id,oldReference.id,'A manual upload must complete before a Blender import');
    const uploaded = asset(41,'source'); pending.resolve(response(uploaded)); await settle();
    assert.equal(app.project().media.source.id,uploaded.id);
    assert.equal(app.project().media.reference.id,reference.id,'Deferred reference must apply after upload');
  }
  {
    const reference = asset(50,'reference'), ending = asset(51,'end_frame');
    const source = asset(52,'source'), mask = asset(53,'mask');
    const app = await studio({running:true});
    app.deliver(reference,{prompt:'Earlier reference prompt'}); app.deliver(ending);
    app.deliver(mask); app.deliver(source,{prompt:'Latest source prompt'});
    await app.complete();
    assert.equal(app.project().media.reference.id,reference.id,'Deferred exports for different roles must both survive');
    assert.equal(app.project().media.end_frame.id,ending.id);
    assert.equal(app.project().media.source.id,source.id);
    assert.equal(app.project().media.mask.id,mask.id,'A deferred source must not discard its newly exported mask');
    assert.equal(app.project().settings.prompt,'Latest source prompt','Source-first asset ordering must preserve the latest received prompt');
  }
  {
    const app = await studio({running:true});
    app.deliver(asset(54,'reference'),{prompt:'First reference'});
    app.deliver(asset(55,'source'),{prompt:'Source prompt'});
    const updatedReference = asset(56,'reference');
    app.deliver(updatedReference,{prompt:'Latest repeated-role prompt'});
    await app.complete();
    assert.equal(app.project().media.reference.id,updatedReference.id,'The most recent export for a role wins');
    assert.equal(app.project().settings.prompt,'Latest repeated-role prompt','Updating an existing role must retain its arrival order');
  }
  {
    const app = await studio(), pending = deferred();
    const restoredSource = asset(70,'source'), imported = asset(71,'source');
    app.control.metadata.set(restoredSource.id,pending.promise);
    const saved = app.project(); saved.media.source = restoredSource; saved.settings.prompt = 'Restored project prompt';
    const restoring = app.element('project-file').onchange({target:{files:[{
      size:100, text:async()=>JSON.stringify(saved)
    }]}});
    await settle();
    assert.equal(app.element('generate').disabled,true,'Restoring project metadata must disable generation');
    app.deliver(imported,{prompt:'Incoming Blender prompt'});
    assert.equal(app.element('prompt').value,'Restored project prompt','A Blender export must wait for project restoration');
    pending.resolve(response(restoredSource)); await restoring; await settle();
    assert.equal(app.project().media.source.id,imported.id,'Late restoration metadata must not overwrite a deferred Blender export');
    assert.equal(app.project().media.mask,undefined,'Import after restoration must clear the restored source mask');
    assert.equal(app.project().settings.prompt,'Incoming Blender prompt');
    assert.equal(app.element('generate').disabled,false,'The restoration guard must reset when metadata finishes');
  }
  {
    const app = await studio(), pending = deferred(), missingSource = asset(72,'source');
    app.control.metadata.set(missingSource.id,pending.promise);
    const saved = app.project(); saved.media.source = missingSource;
    const restoring = app.element('project-file').onchange({target:{files:[{
      size:100, text:async()=>JSON.stringify(saved)
    }]}});
    await settle(); assert.equal(app.element('generate').disabled,true);
    pending.resolve({ok:false,json:async()=>({detail:'Missing source'})}); await restoring; await settle();
    assert.equal(app.element('generate').disabled,false,'Failed asset restoration must release the operation guard');
    const imported = asset(73,'source'); app.deliver(imported);
    assert.equal(app.project().media.source.id,imported.id,'A failed restore must not leave future Blender imports blocked');
  }
  {
    const linked = asset(60,'end_frame');
    const app = await studio({query:`?asset=${linked.id}&prompt=A%20new%20ending`,linked});
    assert.equal(app.project().media.end_frame.id,linked.id);
    assert.equal(app.project().settings.prompt,'A new ending');
    assert.deepEqual(app.historyCalls[0],[null,'','/'],'A consumed import link must be cleared to prevent reimport on reload');
  }
  {
    const app = await studio(), tracking = asset(80,'tracking',{frames:1000,fps:120,width:1920,height:1080,
      frame_start:10,frame_end:1009,coordinates:'normalized_top_left',track_count:3,point_count:40});
    const before = app.project(), inputs = [];
    app.window.addEventListener('vfx-tracking-input',event=>inputs.push(event.detail));
    app.deliver(tracking);
    const project = app.project();
    assert.equal(project.tracking.id,tracking.id,'Tracking is a separately persisted project attachment');
    assert.equal(project.media.tracking,undefined,'Tracking JSON must not be treated as a video material');
    assert.deepEqual(project.settings,before.settings,'Adding tracking must not change inference dimensions, timing or inputs');
    assert.equal(inputs.at(-1).asset.id,tracking.id); assert.equal(inputs.at(-1).source.id,oldSource.id);
    await app.element('generate').onclick();
    const sent = JSON.parse(app.calls.find(call=>call.url==='/api/v1/jobs' && call.options.method==='POST').options.body);
    assert.equal(sent.tracking,undefined); assert.equal(sent.inputs.tracking,undefined);
    assert.equal(Object.values(sent.inputs.controls).includes(tracking.id),false,
      '2D tracking points must never be misrepresented as model conditioning');
    assert.equal(sent.frames,12); assert.equal(sent.fps,24); assert.equal(sent.inputs.source,oldSource.id);
  }
  {
    const app = await studio({running:true}), first = asset(81,'tracking'), last = asset(82,'tracking');
    const source = asset(83,'source',{frames:42,fps:16,width:270,height:480}), reference = asset(84,'reference');
    const received = [];
    app.window.addEventListener('vfx-tracking-input',event=>received.push(event.detail));
    app.deliver(first); app.deliver(source); app.deliver(reference); app.deliver(last);
    assert.equal(app.project().tracking,null,'Blender tracking delivery waits for active inference');
    assert.equal(received.length,0);
    await app.complete();
    const project = app.project();
    assert.equal(project.tracking.id,last.id,'The latest tracking delivery survives exports for all other roles');
    assert.equal(project.media.source.id,source.id); assert.equal(project.media.reference.id,reference.id);
    assert.equal(project.settings.frames,42); assert.equal(project.settings.fps,16);
    assert.equal(received.at(-1).source.id,source.id,'Tracking preview must receive the newly imported source');
  }
  {
    const tracking = asset(85,'tracking'), app = await studio({tracking}), source = asset(86,'source');
    assert.equal(app.project().tracking.id,tracking.id,'Tracking attachment must restore from saved project metadata');
    const received = [], sources = [];
    app.window.addEventListener('vfx-tracking-input',event=>received.push(event.detail));
    app.window.addEventListener('vfx-tracking-source',event=>sources.push(event.detail.source));
    app.deliver(source);
    assert.equal(sources.at(-1).id,source.id,'Replacing the source must notify the independent tracking preview');
    app.window.dispatchEvent(new TestEvent('vfx-request-tracking-source'));
    assert.equal(received.at(-1).asset.id,tracking.id); assert.equal(received.at(-1).source.id,source.id);
    const before = app.project().settings;
    app.window.dispatchEvent(new TestCustomEvent('vfx-tracking-selected',{detail:{asset:null}}));
    assert.equal(app.project().tracking,null,'Removing optional tracking must be persisted');
    assert.deepEqual(app.project().settings,before,'Removing tracking must leave model inputs intact');
    app.window.dispatchEvent(new TestCustomEvent('vfx-tracking-selected',{detail:{asset:asset(87,'source')}}));
    assert.equal(app.project().tracking,null,'The tracking selection event must reject other asset roles');
  }
  {
    const linked = asset(88,'tracking'), app = await studio({query:`?asset=${linked.id}`,linked});
    assert.equal(app.project().tracking.id,linked.id,'A Blender link can import the tracking sidecar');
    assert.equal(app.project().settings.frames,12,'Linked tracking cannot extend the generation timeline');
    assert.equal(app.project().media.source.id,oldSource.id);
  }
  {
    const tracking = asset(89,'tracking'), app = await studio(), pending = deferred();
    app.control.metadata.set(tracking.id,pending.promise);
    const saved = app.project(); saved.tracking = tracking;
    const restoring = app.element('project-file').onchange({target:{files:[{size:100,text:async()=>JSON.stringify(saved)}]}});
    await settle();
    const incoming = asset(90,'tracking'), source = asset(91,'source');
    app.deliver(incoming); app.deliver(source);
    assert.equal(app.element('generate').disabled,true);
    pending.resolve(response(tracking)); await restoring; await settle();
    assert.equal(app.project().tracking.id,incoming.id,'Deferred Blender tracking must replace restored metadata after restoration');
    assert.equal(app.project().media.source.id,source.id);
  }
  {
    for (const selection of [asset(93,'tracking'),null]) {
      const original = asset(92,'tracking'), app = await studio({tracking:original}), pending = deferred();
      app.control.metadata.set(original.id,pending.promise);
      const saved = app.project();
      const restoring = app.element('project-file').onchange({target:{files:[{
        size:100,text:async()=>JSON.stringify(saved)
      }]}});
      await settle();
      assert.equal(app.element('generate').disabled,true);
      app.window.dispatchEvent(new TestCustomEvent('vfx-tracking-selected',{detail:{asset:selection}}));
      assert.equal(app.project().tracking?.id || null,selection?.id || null,
        'Manual tracking selection or removal must take effect during project restoration');
      pending.resolve(response(original)); await restoring; await settle();
      assert.equal(app.project().tracking?.id || null,selection?.id || null,
        'Late restored metadata must not overwrite the user\'s newer tracking selection or removal');
      assert.equal(app.project().settings.frames,12,'Tracking selection race must not alter inference timing');
      assert.equal(app.element('generate').disabled,false);
    }
  }
  {
    const app = await studio({page:'editor'}), source = asset(100,'source'), tracking = asset(101,'tracking');
    app.deliver(source); app.deliver(asset(102,'edges')); app.deliver(tracking);
    assert.deepEqual(app.navigations,[],'Automatic Blender deliveries must not interrupt another page');
    assert.equal(app.page(),'editor'); assert.equal(app.project().mode,'edges');
    app.deliver(source,{manual:true});
    assert.equal(app.page(),'studio','An explicit Blender video transfer opens generation');
    app.deliver(tracking,{manual:true});
    assert.equal(app.page(),'tracking','An explicit tracking transfer opens its own page');
    assert.deepEqual(app.navigations,['studio','tracking']);
  }
  {
    const app = await studio({running:true,page:'blender'}), source = asset(103,'source');
    app.deliver(source,{manual:true});
    assert.deepEqual(app.navigations,[],'A queued manual transfer must wait for the current operation');
    await app.complete(); assert.deepEqual(app.navigations,['studio']);
    assert.equal(app.project().media.source.id,source.id);
  }
  {
    const linked = asset(104,'tracking');
    const app = await studio({query:`?asset=${linked.id}`,hash:'#/tracking',page:'tracking',linked});
    assert.deepEqual(app.historyCalls[0],[null,'','/#/tracking'],'Consuming a Blender link must preserve the current route');
    assert.equal(app.project().tracking.id,linked.id); assert.deepEqual(app.navigations,[]);
  }
  {
    const app = await studio({page:'history',withHistory:true});
    assert.deepEqual(app.navigations,[],'Refreshing history must not change the page');
    const row = app.element('history-list').options[0]; assert(row,'A generation row is rendered');
    await row.onclick();
    assert.deepEqual(app.navigations,['studio']); assert.equal(app.element('viewer').scrollCalls,1);
    assert.equal(app.element('output').src,app.job.result_url);
  }
  {
    const app = await studio();
    app.document.querySelector('mode-edges').click();
    assert.equal(app.project().mode,'edges');
    assert.deepEqual(app.navigations,[],'Selecting an existing edges input must not open the Canny page');
    app.control.edgeJob = {id:'edge-job',status:'completed',asset:asset(105,'edges')};
    await app.element('edge-create').onclick();
    assert.deepEqual(app.navigations,[],'Completing background edge processing must not change the page');
    app.element('edge-use').click();
    assert.deepEqual(app.navigations,['studio']); assert.equal(app.project().mode,'edges');
    assert.equal(app.document.querySelector('.materials').scrollCalls,1);
  }
  {
    const app = await studio({page:'editor'}), edited = asset(106,'source');
    app.window.dispatchEvent(new TestCustomEvent('vfx-use-edited',{detail:edited}));
    assert.deepEqual(app.navigations,['studio']); assert.equal(app.project().media.source.id,edited.id);
    assert.equal(app.project().media.mask,undefined);
  }
  {
    const app = await studio({page:'history',loadEditor:true});
    app.window.dispatchEvent(new TestEvent('vfx-open-editor'));
    assert.deepEqual(app.navigations,['editor'],'The editor open event must use page navigation');
    app.window.dispatchEvent(new TestCustomEvent('vfx-editor-input',{detail:{generation:app.job.id}}));
    await settle();
    assert.deepEqual(app.navigations,['editor','editor'],'Passing a generation to the editor must open its page');
    const info = app.calls.find(call=>call.url==='/api/v1/edit-info');
    assert.equal(JSON.parse(info.options.body).generation,app.job.id);
    assert.match(app.element('edit-source-name').textContent,/Generated video/);
  }
  console.log('Blender import integration: asset isolation, deferral, import links, page transfers, history selection and editor input passed.');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
