'use strict';
// Exercise browser behaviour without an installed browser driver: requests, DOM
// callbacks, timers and object URL ownership are controlled by this harness.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'../web/blender.js'),'utf8');

function harness({autoLoad=true,page=null}={}) {
  const tasks=new Map(), handlers=new Map(), events=[], requests=[], elements=new Map(), urls=new Set(), revoked=[];
  let taskId=0, urlId=0;
  const state={id:'session',revision:1,status:'live',scene:'Scene',frame:2,frame_start:1,frame_end:20,kind:'viewport',message:'Live',image_url:'/preview?r=1',asset:{id:'asset',url:'/assets/asset'},asset_revision:1,prompt:'hello'};
  const h={state,tasks,handlers,events,requests,urls,revoked,responseOk:true,fetchHook:null};
  const pageWrapper=page===null?null:{hidden:page!=='blender'};
  function element(id) {
    if (!elements.has(id)) {
      const item={hidden:false,textContent:'',dataset:{},style:{},setAttribute(){},removeAttribute(key){if(key==='src')item._src='';}};
      Object.defineProperty(item,'src',{get(){return item._src;},set(value){item._src=value;if(autoLoad && value.startsWith('blob:'))queueMicrotask(()=>item.onload?.());}});
      elements.set(id,item);
    }
    return elements.get(id);
  }
  h.element=element;
  const document={hidden:false,getElementById:element,querySelector:selector=>selector==='[data-page="blender"]'?pageWrapper:null,
    addEventListener(name,callback){handlers.set('doc:'+name,callback);}};
  h.document=document;
  const window={addEventListener(name,callback){handlers.set(name,callback);},dispatchEvent(event){events.push(event);}};
  class LocalURL extends URL {
    static createObjectURL(){const value='blob:test-'+(++urlId);urls.add(value);return value;}
    static revokeObjectURL(value){revoked.push(value);urls.delete(value);}
  }
  vm.runInNewContext(source,{
    document,window,location:{href:'http://localhost:7866/',origin:'http://localhost:7866'},URL:LocalURL,AbortController,
    CustomEvent:class {constructor(type,options){this.type=type;this.detail=options.detail;}},
    setTimeout(callback,delay){const id=++taskId;tasks.set(id,{callback,delay});return id;},clearTimeout(id){tasks.delete(id);},
    fetch:async url=>{
      requests.push(url);if(h.fetchHook)await h.fetchHook(url);
      return url.includes('integrations/blender')?{ok:h.responseOk,json:async()=>h.state}:{ok:true,blob:async()=>({type:'image/jpeg'})};
    },
  });
  h.poll=async()=>{
    const entry=[...tasks].find(([,task])=>task.delay!==8000);assert(entry,'next poll scheduled');
    tasks.delete(entry[0]);await entry[1].callback();await Promise.resolve();
  };
  h.nextDelay=()=>[...tasks.values()].find(task=>task.delay!==8000)?.delay;
  h.imageRequests=()=>requests.filter(url=>url.includes('/preview'));
  h.changePage=next=>{
    if(pageWrapper)pageWrapper.hidden=next!=='blender';
    handlers.get('vfx-page-changed')({detail:{page:next}});
  };
  return h;
}

async function lifecycle() {
  const h=harness();await h.poll();
  assert.equal(h.events.length,1);assert.equal(h.events[0].detail.prompt,'hello');assert.equal(h.element('blender-image').hidden,false);assert.equal(h.urls.size,1);assert.equal(h.nextDelay(),500);
  await h.poll();assert.equal(h.events.length,1);assert.equal(h.imageRequests().length,1);
  h.state={...h.state,revision:2,image_url:'/preview?r=2'};await h.poll();assert.equal(h.urls.size,1);assert.equal(h.revoked.length,1);
  h.element('blender-use').onclick();assert.equal(h.events.length,2);assert.equal(h.events[1].detail.manual,true);
  h.element('blender-pause').onclick();h.state={...h.state,revision:3,image_url:'/preview?r=3'};await h.poll();assert.equal(h.imageRequests().length,2);
  h.element('blender-pause').onclick();await h.poll();assert.equal(h.imageRequests().length,3);assert.equal(h.urls.size,1);
  h.state={...h.state,revision:4,image_url:'https://external.example/image.jpg',status:'completed'};await h.poll();assert(!h.requests.some(url=>url.includes('external.example')));assert.equal(h.nextDelay(),3000);
  h.handlers.get('pagehide')();assert.equal(h.urls.size,0);assert.equal(h.tasks.size,0);
}
async function pendingImageCleanup() {
  const h=harness({autoLoad:false});await h.poll();
  const onload=h.element('blender-image').onload;
  assert.equal(h.urls.size,1);h.handlers.get('pagehide')();onload();
  assert.equal(h.urls.size,0);assert.equal(h.element('blender-image').hidden,true);assert.equal(h.tasks.size,0);
}
async function pauseDuringDecode() {
  const h=harness({autoLoad:false});await h.poll();h.element('blender-image').onload();
  const previous=h.element('blender-image').src;
  h.state={...h.state,revision:2,image_url:'/preview?r=2'};await h.poll();
  const onload=h.element('blender-image').onload;h.element('blender-pause').onclick();onload();
  assert.equal(h.urls.size,1);assert.equal(h.element('blender-image').src,previous);
  h.handlers.get('pagehide')();
}
async function connectionFailure() {
  const h=harness();h.responseOk=false;await h.poll();assert.equal(h.nextDelay(),2000);
  await h.poll();assert.equal(h.nextDelay(),4000);assert.equal(h.element('blender-preview-error').hidden,false);
  h.responseOk=true;h.state.status='stopped';await h.poll();assert.equal(h.nextDelay(),3000);assert.equal(h.element('blender-preview-error').hidden,true);
  h.handlers.get('pagehide')();
}
async function nonOverlappingRefresh() {
  const h=harness();let release;
  h.fetchHook=url=>url.includes('integrations/blender')?new Promise(resolve=>{release=resolve;}):undefined;
  const pending=h.poll();await Promise.resolve();assert.equal(h.requests.length,1);
  h.element('blender-refresh').onclick();h.element('blender-refresh').onclick();assert.equal(h.requests.length,1);
  release();await pending;assert.equal(h.nextDelay(),0);h.handlers.get('pagehide')();
}
async function hiddenPreviewAndUntrustedAsset() {
  const h=harness();h.document.hidden=true;h.state.asset.url='https://external.example/video.mp4';await h.poll();
  assert.equal(h.imageRequests().length,0);assert.equal(h.events.length,0);assert.equal(h.element('blender-use').hidden,true);assert.equal(h.nextDelay(),5000);
  h.handlers.get('pagehide')();
}
async function deliveriesBetweenPolls() {
  const h=harness();h.state={...h.state,asset:null,image_url:null,deliveries:[]};await h.poll();assert.equal(h.events.length,0);
  const reference={id:'reference',role:'reference',url:'/assets/reference'}, ending={id:'ending',role:'end_frame',url:'/assets/ending'};
  h.state={...h.state,asset:ending,asset_revision:2,prompt:'ending prompt',deliveries:[{revision:2,asset:ending,prompt:'ending prompt'},{revision:1,asset:reference,prompt:'reference prompt'}]};
  await h.poll();
  assert.deepEqual(h.events.map(event=>event.detail.asset.id),['reference','ending']);
  assert.deepEqual(h.events.map(event=>event.detail.prompt),['reference prompt','ending prompt']);
  await h.poll();assert.equal(h.events.length,2,'retained deliveries and latest state.asset must not be duplicated');
  const video={id:'video',role:'source',url:'/assets/video'};
  h.state={...h.state,id:'next-session',asset:video,asset_revision:3,prompt:'video prompt',deliveries:[...h.state.deliveries,{revision:3,asset:video,prompt:'video prompt'}]};
  await h.poll();assert.equal(h.events.length,3);assert.equal(h.events[2].detail.asset.id,'video');
  h.element('blender-use').onclick();assert.equal(h.events.length,4);assert.equal(h.events[3].detail.asset.id,'video');assert.equal(h.events[3].detail.manual,true);
  h.handlers.get('pagehide')();
}
(async()=>{
  for(const test of [lifecycle,pendingImageCleanup,pauseDuringDecode,connectionFailure,nonOverlappingRefresh,hiddenPreviewAndUntrustedAsset,deliveriesBetweenPolls,hiddenPageStillDeliversAssets,leavingPageDuringDecode]){await test();console.log('PASS '+test.name);}
})().catch(error=>{console.error(error);process.exitCode=1;});

async function hiddenPageStillDeliversAssets() {
  const h=harness({page:'editor'});
  h.state={...h.state,deliveries:[{revision:1,asset:h.state.asset,prompt:'hello'}]};
  await h.poll();
  assert.equal(h.document.hidden,false,'The browser tab is active while another app page is open');
  assert.equal(h.imageRequests().length,0); assert.equal(h.urls.size,0);
  assert.equal(h.events[0].detail.asset.id,'asset','Hidden Blender must still deliver exports');
  assert.equal(h.nextDelay(),3000,'Hidden live preview must not poll at the visible frame rate');
  const tracking={id:'tracking',role:'tracking',url:'/assets/tracking'};
  h.state={...h.state,deliveries:[...h.state.deliveries,{revision:2,asset:tracking,prompt:''}]};
  await h.poll(); assert.equal(h.events[1].detail.asset.id,'tracking');
  h.changePage('blender'); assert.equal(h.nextDelay(),0); await h.poll();
  assert.equal(h.imageRequests().length,1); assert.equal(h.urls.size,1); assert.equal(h.nextDelay(),500);
  assert.equal(h.events.length,2,'Returning to Blender must not repeat delivered exports');
  h.changePage('history'); h.state={...h.state,image_url:'/preview?r=2'}; await h.poll();
  assert.equal(h.imageRequests().length,1,'Leaving Blender suspends preview downloads');
  h.changePage('blender'); await h.poll();
  assert.equal(h.imageRequests().length,2); assert.equal(h.urls.size,1);
  h.handlers.get('pagehide')();
}
async function leavingPageDuringDecode() {
  const h=harness({autoLoad:false,page:'blender'}); await h.poll();
  const onload=h.element('blender-image').onload;
  h.changePage('tracking'); onload();
  assert.equal(h.urls.size,0,'A pending preview discarded after navigation must release its object URL');
  assert.equal(h.element('blender-image').hidden,true);
  h.changePage('blender'); await h.poll(); h.element('blender-image').onload();
  assert.equal(h.element('blender-image').hidden,false); assert.equal(h.urls.size,1);
  assert.equal(h.events.length,1,'Preview recovery must preserve export deduplication');
  h.handlers.get('pagehide')();
}
