'use strict';
// Execute the shipped resource controls with DOM and HTTP fixtures. No inference
// or resource throttling is simulated by this UI-only test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class Element {
  constructor(id) {
    this.id = id; this.value = ''; this.checked = false; this.hidden = false;
    this.disabled = false; this.textContent = ''; this.attributes = new Map(); this.listeners = new Map();
  }
  addEventListener(type, callback) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(callback);
  }
  setAttribute(name, value) { this.attributes.set(name, value); }
  async dispatch(type, detail) {
    const event = {type, target: this, detail, preventDefault() {this.defaultPrevented = true;}};
    for (const callback of this.listeners.get(type) || []) await callback(event);
    return event;
  }
}

const bytes = 1073741824;
const defaults={ram_limit_gb:0,cpu_percent:100,cpu_threads:0,turbo_enabled:false,turbo_reserve_gb:2,turbo_cpu_target:95};
const settingsFor=extra=>({...defaults,...extra});
const fixture = (extra={}) => ({
  system:{logical_cpus:16,physical_cpus:8,total_ram_bytes:32 * bytes,available_ram_bytes:17 * bytes,
    platform:'Windows',cpu_limit_supported:true,ram_limit_supported:true,turbo_supported:true},active_job:null,...extra,
  settings:settingsFor(extra.settings)});
const response = body => ({ok:true,json:async()=>structuredClone(body)});
const failure = detail => ({ok:false,json:async()=>({detail})});
const deferred = () => {let resolve;const promise = new Promise(done=>{resolve=done;});return {promise,resolve};};
async function settle() {for (let count=0;count<4;count++) await new Promise(done=>setImmediate(done));}

async function app(initial=fixture(), delayed=false) {
  const elements = new Map(), calls = [], get = deferred(), pending = {get:null,put:null};
  const element = id => {if (!elements.has(id)) elements.set(id,new Element(id));return elements.get(id);};
  for (const [id,value] of Object.entries({'resource-ram':0,'resource-cpu-percent':100,'resource-cpu-number':100,
    'resource-cpu-threads':0,'resource-turbo-target':95,'resource-turbo-reserve':2})) element(id).value=String(value);
  element('resource-all-cores').checked=true;
  let reply=initial;
  const window=new Element('window');
  const context={document:{getElementById:element},window,console,
    // Access to project state would violate resource/settings separation.
    localStorage:{getItem() {throw new Error('Resource controls cannot access project state');},
      setItem() {throw new Error('Resource controls cannot modify project state');}},
    async fetch(url,options={}) {
      calls.push({url,options});assert.equal(url,'/api/v1/resources');
      if (options.method==='PUT') {
        if (pending.put) return pending.put.promise;
        reply={...reply,settings:JSON.parse(options.body)};return response(reply);
      }
      if (pending.get) return pending.get.promise;
      if (delayed && calls.length===1) return get.promise;
      return reply && reply.ok !== undefined ? reply : response(reply);
    }};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../web/resources.js'),'utf8'),context,{filename:'resources.js'});
  await settle();
  return {element,calls,pending,initial:get,putCalls:()=>calls.filter(call=>call.options.method==='PUT'),
    async job(value) {await window.dispatch('vfx-job-status',value);},
    async turbo(checked) {element('resource-turbo-enabled').checked=checked;await element('resource-turbo-enabled').dispatch('change');},
    async input(id,value) {element(id).value=String(value);await element(id).dispatch('input');},
    async submit() {const result=await element('resources-form').dispatch('submit');await settle();return result;},
    async all(checked) {element('resource-all-cores').checked=checked;await element('resource-all-cores').dispatch('change');},
    async refresh() {await element('resources-refresh').dispatch('click');await settle();}};
}

async function main() {
  const html=fs.readFileSync(path.join(__dirname,'../web/index.html'),'utf8');
  assert.match(html,/<section[^>]*id="resources"[^>]*aria-labelledby="resources-title"/);
  assert.match(html,/<script src="resources\.js"><\/script>/);
  assert.match(html,/<link rel="stylesheet" href="resources\.css">/);
  assert.match(html,/<input id="resource-ram"[^>]*step="any"/,'Manual fractional RAM values are supported');
  {
    const ui=await app(fixture(),true);
    assert.equal(ui.calls.length,1);assert.equal(ui.element('resources-save').disabled,true);
    assert.equal(ui.element('resource-ram').disabled,true);assert.equal(ui.element('resources-refresh').disabled,true);
    await ui.submit();assert.equal(ui.putCalls().length,0,'Loading cannot submit settings');
    ui.initial.resolve(response(fixture()));await settle();
    assert.equal(ui.element('resources-save').disabled,false);
    assert.equal(ui.element('resource-cpu-threads').disabled,true);
    assert.equal(ui.element('resource-all-cores').checked,true);
    assert.equal(ui.element('resource-cpu-threads').max,'16');
    assert.equal(Number(ui.element('resource-ram').max),32 - 2 / 1024);
    assert.match(ui.element('resources-system').textContent,/RAM: 32 ГБ · доступно: 17 ГБ · логических ядер: 16 · физических ядер: 8/);
    assert.match(ui.element('resource-threads-note').textContent,/все 16/);
  }
  {
    const ui=await app(fixture({active_job:'running-job'}));
    assert.match(ui.element('resources-apply-note').textContent,/её ресурсы не изменятся/);
    await ui.input('resource-cpu-percent',50);assert.equal(ui.element('resource-cpu-number').value,'50');
    await ui.input('resource-cpu-number',35);assert.equal(ui.element('resource-cpu-percent').value,'35');
    await ui.all(false);assert.equal(ui.element('resource-cpu-threads').value,'16');
    assert.equal(ui.element('resource-cpu-threads').disabled,false);
    await ui.input('resource-cpu-threads',6);await ui.all(true);assert.equal(ui.element('resource-cpu-threads').value,'0');
    await ui.all(false);assert.equal(ui.element('resource-cpu-threads').value,'6');
    await ui.input('resource-ram',.25);const event=await ui.submit();assert.equal(event.defaultPrevented,true);
    assert.deepEqual(JSON.parse(ui.putCalls()[0].options.body),settingsFor({ram_limit_gb:.25,cpu_percent:35,cpu_threads:6}));
    assert.equal(ui.putCalls()[0].options.headers['Content-Type'],'application/json');
    assert.equal(ui.element('resources-error').hidden,true);assert.match(ui.element('resources-status').textContent,/Сохранено/);
  }
  {
    const ui=await app();await ui.input('resource-ram',4);await ui.input('resource-cpu-number',20);
    await ui.all(false);await ui.input('resource-cpu-threads',3);
    await ui.element('resources-all').dispatch('click');
    assert.equal(ui.element('resource-ram').value,'4','All-core preset must preserve the chosen RAM cap');
    assert.equal(ui.element('resource-cpu-number').value,'100');
    assert.equal(ui.element('resource-cpu-threads').value,'0');
    await ui.submit();assert.deepEqual(JSON.parse(ui.putCalls()[0].options.body),settingsFor({ram_limit_gb:4,cpu_percent:100,cpu_threads:0}));
    await ui.input('resource-ram',0);await ui.submit();assert.equal(JSON.parse(ui.putCalls()[1].options.body).ram_limit_gb,0);
  }
  {
    const ui=await app();const pending=deferred();ui.pending.put=pending;
    await ui.input('resource-ram',8);const submission=ui.submit();await settle();
    assert.equal(ui.element('resources-save').disabled,true);assert.equal(ui.element('resources-refresh').disabled,true);
    assert.equal(ui.element('resource-cpu-percent').disabled,true);assert.equal(ui.element('resource-all-cores').disabled,true);
    await ui.submit();await ui.refresh();await ui.element('resources-all').dispatch('click');
    assert.equal(ui.putCalls().length,1,'Duplicate clicks cannot send competing updates');assert.equal(ui.calls.length,2);
    pending.resolve(response(fixture({settings:{ram_limit_gb:8,cpu_percent:100,cpu_threads:0}})));await submission;
    assert.equal(ui.element('resources-save').disabled,false);assert.match(ui.element('resources-status').textContent,/Сохранено/);
  }
  {
    const ui=await app();const pending=deferred();ui.pending.put=pending;
    await ui.input('resource-ram',12);const submission=ui.submit();await settle();
    pending.resolve(failure('Ошибка записи настроек'));await submission;
    assert.equal(ui.element('resources-error').textContent,'Ошибка записи настроек');
    assert.equal(ui.element('resources-status').textContent,'');assert.equal(ui.element('resource-ram').value,'12');
    assert.equal(ui.element('resources-save').disabled,false);ui.pending.put=null;await ui.submit();
    assert.match(ui.element('resources-status').textContent,/Сохранено/);assert.equal(ui.element('resources-error').hidden,true);
    await ui.input('resource-ram',6);assert.equal(ui.element('resources-status').textContent,'','Unsaved edits clear the previous success');
  }
  const invalidCases=[
    ['resource-ram','',/предел RAM/],['resource-ram',-.5,/предел RAM/],['resource-ram',.01,/0,125/],
    ['resource-ram',33,/объём физической памяти/],['resource-ram','NaN',/предел RAM/],
    ['resource-cpu-number',0,/от 1 до 100/],['resource-cpu-number',101,/от 1 до 100/],
    ['resource-cpu-number',1.5,/целым числом/],['resource-cpu-number','',/от 1 до 100/],
    ['resource-cpu-threads',17,/от 0 до 16/],['resource-cpu-threads',-1,/от 0 до 16/],
    ['resource-cpu-threads',2.5,/от 0 до 16/],['resource-cpu-threads','',/от 0 до 16/]
  ];
  for (const [id,value,message] of invalidCases) {
    const ui=await app();if(id==='resource-cpu-threads') await ui.all(false);
    await ui.input(id,value);await ui.submit();assert.equal(ui.putCalls().length,0,id+' invalid value cannot reach API');
    assert.match(ui.element('resources-error').textContent,message);assert.equal(ui.element('resources-status').textContent,'');
  }
  {
    const ui=await app();await ui.all(false);await ui.input('resource-cpu-threads',0);
    assert.equal(ui.element('resource-all-cores').checked,true);assert.equal(ui.element('resource-cpu-threads').disabled,true);
    await ui.submit();assert.equal(JSON.parse(ui.putCalls()[0].options.body).cpu_threads,0);
  }
  {
    const reply=fixture();reply.system.cpu_limit_supported=reply.system.ram_limit_supported=reply.system.turbo_supported=false;
    reply.system.physical_cpus=null;const ui=await app(reply);
    assert.equal(ui.element('resource-ram').disabled,true);assert.equal(ui.element('resource-cpu-number').disabled,true);
    assert.equal(ui.element('resource-all-cores').disabled,false);await ui.all(false);
    assert.equal(ui.element('resource-cpu-threads').disabled,false);
    assert.match(ui.element('resource-ram-note').textContent,/недоступно/);
    assert.equal(ui.element('resource-memory-explanation').hidden,true);
    assert.doesNotMatch(ui.element('resources-system').textContent,/физических ядер/);
    await ui.submit();assert.deepEqual(JSON.parse(ui.putCalls()[0].options.body),settingsFor({ram_limit_gb:0,cpu_percent:100,cpu_threads:16}));
  }
  {
    const ui=await app(failure('Ресурсы временно недоступны'));
    assert.equal(ui.element('resources-save').disabled,true);assert.equal(ui.element('resources-refresh').disabled,false);
    assert.equal(ui.element('resources-error').textContent,'Ресурсы временно недоступны');
    const pending=deferred();ui.pending.get=pending;const retry=ui.refresh();await settle();
    pending.resolve(response(fixture()));await retry;
    assert.equal(ui.element('resources-save').disabled,false);assert.equal(ui.element('resources-error').hidden,true);
  }
  {
    const reply=fixture();
    Object.assign(reply.system,{platform:'Linux',total_ram_bytes:null,available_ram_bytes:null,
      physical_cpus:null,cpu_limit_supported:false,ram_limit_supported:false,turbo_supported:false});
    const ui=await app(reply);
    assert.match(ui.element('resources-system').textContent,/RAM: нет данных · доступно: нет данных/);
    await ui.all(false);await ui.input('resource-cpu-threads',3);await ui.submit();
    assert.equal(ui.element('resources-error').hidden,true,'Unknown physical RAM cannot reject valid unrestricted settings');
    assert.deepEqual(JSON.parse(ui.putCalls()[0].options.body),settingsFor({ram_limit_gb:0,cpu_percent:100,cpu_threads:3}));
    assert.match(ui.element('resources-status').textContent,/Сохранено/);
  }
  {
    const ui=await app({settings:{ram_limit_gb:0,cpu_percent:100,cpu_threads:0},system:{logical_cpus:0}});
    assert.equal(ui.element('resources-save').disabled,true);assert.match(ui.element('resources-error').textContent,/некорректные настройки/);
  }
  {
    const ui=await app();const pending=deferred();ui.pending.put=pending;const submission=ui.submit();await settle();
    pending.resolve(response({settings:{ram_limit_gb:0,cpu_percent:101,cpu_threads:0},system:fixture().system}));await submission;
    assert.equal(ui.element('resources-status').textContent,'');assert.match(ui.element('resources-error').textContent,/некорректные настройки/);
    assert.equal(ui.element('resource-cpu-number').value,'100','Malformed replies cannot silently replace draft settings');
  }
  {
    const ui=await app();
    assert.equal(ui.element('resource-turbo-enabled').checked,false);
    assert.equal(ui.element('resource-turbo-target').disabled,true);
    assert.equal(ui.element('resource-turbo-reserve').disabled,true);
    await ui.all(false);await ui.input('resource-cpu-threads',3);
    await ui.input('resource-ram',8);await ui.input('resource-cpu-number',35);await ui.turbo(true);
    assert.equal(ui.element('resource-all-cores').checked,true);
    assert.equal(ui.element('resource-all-cores').disabled,true);
    assert.equal(ui.element('resource-cpu-threads').value,'0');
    assert.equal(ui.element('resource-turbo-target').disabled,false);
    assert.equal(ui.element('resource-ram').value,'0','Enabling Turbo removes the previous fixed RAM cap');
    assert.equal(ui.element('resource-cpu-number').value,'100','Enabling Turbo permits all available useful CPU power');
    await ui.input('resource-cpu-number',35);await ui.input('resource-turbo-target',90);await ui.input('resource-turbo-reserve',1.5);
    await ui.submit();assert.deepEqual(JSON.parse(ui.putCalls()[0].options.body),settingsFor({cpu_percent:35,
      turbo_enabled:true,turbo_cpu_target:90,turbo_reserve_gb:1.5}),'Turbo preserves the manual CPU ceiling and uses all numerical threads');
    assert.equal(ui.element('resource-turbo-enabled').checked,true);
    assert.match(ui.element('resource-turbo-state').textContent,/готов к следующей/);
    await ui.turbo(false);assert.equal(ui.element('resource-all-cores').disabled,false);
    assert.equal(ui.element('resource-turbo-target').disabled,true);
  }
  for(const [id,value,message] of [
    ['resource-turbo-target',9,/от 10 до 99/],['resource-turbo-target',100,/от 10 до 99/],
    ['resource-turbo-target',90.5,/целым числом/],['resource-turbo-target','',/от 10 до 99/],
    ['resource-turbo-reserve',.4,/0,5/],['resource-turbo-reserve','NaN',/0,5/],
    ['resource-turbo-reserve',31.875,/оставлять генератору/],['resource-turbo-reserve',32,/оставлять генератору/]
  ]){
    const ui=await app();await ui.turbo(true);await ui.input(id,value);await ui.submit();
    assert.equal(ui.putCalls().length,0,'Invalid Turbo settings cannot reach the API');
    assert.match(ui.element('resources-error').textContent,message);
  }
  {
    const reply=fixture();reply.system.turbo_supported=false;const ui=await app(reply);
    assert.equal(ui.element('resource-turbo-enabled').disabled,true);
    assert.match(ui.element('resource-turbo-note').textContent,/недоступен/);
    await ui.turbo(true);await ui.submit();assert.equal(ui.putCalls().length,0);
    assert.match(ui.element('resources-error').textContent,/недоступен/);
  }
  {
    const ui=await app(fixture({settings:{turbo_enabled:true,turbo_cpu_target:95,turbo_reserve_gb:2}}));
    assert.equal(ui.element('resource-turbo-enabled').checked,true);
    assert.equal(ui.element('resource-all-cores').disabled,true);
    assert.equal(ui.element('resource-turbo-target').value,'95');
    await ui.job({id:'active',status:'running',resource_usage:{resident_ram_mb:3072},resource_turbo:{state:'headroom',reason:'cpu_headroom',
      system_cpu_percent:94.6,cpu_ceiling_percent:70,worker_cpu_percent:65,available_ram_gb:4.75,available_commit_gb:7.2,reserve_gb:2,
      gpus:[{index:0,name:'GTX 1650',utilization_percent:87,memory_used_mb:3072,memory_total_mb:4096}]}});
    assert.match(ui.element('resource-turbo-state').textContent,/освобождает ресурсы/);
    assert.match(ui.element('resource-turbo-metrics').textContent,/CPU всего ПК: 95% · Предел генератора: 70%/);
    assert.match(ui.element('resource-turbo-metrics').textContent,/Свободно RAM: 4,8 ГБ/);
    assert.match(ui.element('resource-turbo-metrics').textContent,/CPU генератора: 65% · RAM генератора: 3 ГБ/);
    assert.match(ui.element('resource-turbo-gpus').textContent,/GPU 0 · GTX 1650 · загрузка 87% · VRAM 3 \/ 4 ГБ/);
    assert.match(ui.element('resource-turbo-gpus').textContent,/все процессы/);
    assert.match(ui.element('resource-turbo-reason').textContent,/Другие процессы/);
    assert.equal(ui.calls.length,1,'Telemetry consumes the existing job event without extra polling');
    await ui.job({id:'history',status:'completed',resource_turbo:{state:'stopped'}});
    assert.match(ui.element('resource-turbo-state').textContent,/освобождает ресурсы/,'History cannot replace live generator telemetry');
    await ui.job({id:'active',status:'running',resource_turbo:{state:'memory_pressure',reason:'memory_reserve',
      system_cpu_percent:null,cpu_ceiling_percent:10,available_ram_gb:1.5,available_commit_gb:1,reserve_gb:2}});
    assert.match(ui.element('resource-turbo-state').textContent,/мало памяти/);
    assert.doesNotMatch(ui.element('resource-turbo-metrics').textContent,/CPU всего ПК/,'Unknown CPU is not rendered as zero');
    assert.equal(ui.element('resource-turbo-telemetry').attributes.get('data-state'),'memory_pressure');
    assert.equal(ui.element('resource-turbo-gpus').textContent,'GPU: нет данных мониторинга.','Missing GPU telemetry is not rendered as idle hardware');
    await ui.job({id:'active',status:'completed',resource_turbo:{state:'stopped',reason:'stopped'}});
    assert.equal(ui.element('resource-turbo-metrics').textContent,'','Completed jobs cannot retain apparently live metrics');
    assert.match(ui.element('resource-turbo-state').textContent,/следующей генерации/);
    await ui.job({id:'plain',status:'running',resources:{turbo_enabled:false}});
    assert.equal(ui.element('resource-turbo-state').textContent,'Текущая генерация без Turbo');
    await ui.job({id:'plain',status:'running',resources:{turbo_enabled:true}});
    assert.equal(ui.element('resource-turbo-state').textContent,'Ожидаем данные Turbo');
  }
  console.log('Resource UI: 36 cases passed (limits, persistence, Turbo validation, all cores and live telemetry).');
}
main().catch(problem=>{console.error(problem);process.exitCode=1;});
