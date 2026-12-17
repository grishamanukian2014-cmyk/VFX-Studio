'use strict';
// Run the actual browser script with a controlled DOM, media clock and canvas.
// Assertions cover visible coordinates and transfers, rather than private APIs.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const script=fs.readFileSync(path.join(__dirname,'../web/tracking.js'),'utf8');
const data={format:'vfx-studio-tracking',version:1,width:1920,height:1080,fps:24,
  frame_start:10,frame_end:13,source_frame_start:1,coordinates:'normalized_top_left',source_name:'clip.mp4',
  tracks:[{id:'one',name:'<b>Track 1</b>',points:[{frame:10,x:.25,y:.5},{frame:11,x:.35,y:.5},{frame:13,x:.5,y:.5}]},
    {id:'two',name:'Track 2',points:[{frame:10,x:1,y:0}]}]};
const asset={id:'track',role:'tracking',name:'clip-tracking.json',url:'/api/v1/assets/track'};
const videoAsset={id:'clip',role:'source',name:'clip.mp4',width:1920,height:1080,fps:24,frames:100,url:'/api/v1/assets/clip'};
const response=body=>({ok:true,json:async()=>body});
const deferred=()=>{let resolve;return {promise:new Promise(done=>{resolve=done;}),resolve};};
async function settle(){for(let i=0;i<8;i++)await new Promise(resolve=>setImmediate(resolve));}
function harness({page=null}={}) {
  const elements=new Map(),handlers=new Map(),events=[],requests=[],calls=[];
  const h={elements,handlers,events,requests,calls,fetchHook:null,dispatchHook:null};
  const pageWrapper=page===null?null:{hidden:page!=='tracking'};
  const context={};
  for(const name of ['setTransform','save','restore','beginPath','rect','clip','arc','fill','stroke','moveTo','lineTo','strokeText','fillText'])
    context[name]=(...args)=>calls.push({name,args});
  context.clearRect=()=>{calls.length=0;};
  class Element {
    constructor(id='') {this.id=id;this.hidden=false;this.value='';this.checked=false;this.disabled=false;this.dataset={};this.children=[];this.textContent='';this.attrs={};this.events=new Map();this.currentTime=0;this.paused=true;this.videoWidth=0;this.videoHeight=0;this.duration=100;this.seeking=false;this.open=false;}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;}
    addEventListener(name,fn){this.events.set(name,fn);}
    getBoundingClientRect(){return pageWrapper?.hidden?{width:0,height:0}:{width:400,height:300};}
    getContext(){return context;}
    removeAttribute(name){delete this.attrs[name];if(name==='src')this.src='';}
    load(){}
    pause(){this.paused=true;this.onpause?.();}
    async play(){this.paused=false;this.onplay?.();}
    click(){return this.onclick?.();}
    requestVideoFrameCallback(fn){this.callback=fn;return 1;}
    cancelVideoFrameCallback(){this.callback=null;}
  }
  const element=id=>{if(!elements.has(id))elements.set(id,new Element(id));return elements.get(id);}; h.element=element;
  for(const [id,value] of Object.entries({'tracking-size':'5','tracking-color':'#78d8b5','tracking-trail':'0','tracking-offset':'0'}))element(id).value=value;
  element('tracking-visible').checked=element('tracking-labels').checked=true;
  const document={hidden:false,getElementById:element,createElement:tag=>new Element(tag),
    querySelector:selector=>selector==='[data-page="tracking"]'?pageWrapper:null,addEventListener(name,fn){handlers.set('doc:'+name,fn);}};
  const window={devicePixelRatio:1,addEventListener(name,fn){handlers.set(name,fn);},dispatchEvent(event){events.push(event);h.dispatchHook?.(event);}};
  class FormData {constructor(){this.fields=new Map();}append(name,value){this.fields.set(name,value);}}
  vm.runInNewContext(script,{document,window,location:{href:'http://localhost:7866/',origin:'http://localhost:7866'},URL,AbortController,FormData,
    CustomEvent:class{constructor(type,options){this.type=type;this.detail=options.detail;}},
    fetch:async(url,options={})=>{requests.push({url,options});return h.fetchHook?await h.fetchHook(url,options):response(data);}});
  h.input=(item=asset,source=videoAsset)=>handlers.get('vfx-tracking-input')({detail:{asset:item,source}});
  h.metadata=(time=0)=>{const v=element('tracking-video');v.videoWidth=1920;v.videoHeight=1080;v.currentTime=time;v.onloadedmetadata();};
  h.at=frame=>{const slider=element('tracking-frame');slider.value=String(frame);slider.oninput();};
  h.frame=(time)=>{const v=element('tracking-video');v.currentTime=time;const fn=v.callback;v.callback=null;fn?.(0,{mediaTime:time});};
  h.changePage=next=>{
    if(pageWrapper)pageWrapper.hidden=next!=='tracking';
    handlers.get('vfx-page-changed')({detail:{page:next}});
  };
  return h;
}
async function exactPointsAndLetterboxing(){
  const h=harness();assert.equal(h.events[0].type,'vfx-request-tracking-source');await h.input();h.metadata(9/24);
  assert.equal(h.element('tracking-frame-value').textContent,'Кадр 10');
  let arcs=h.calls.filter(item=>item.name==='arc');assert.equal(arcs.length,2);
  assert.deepEqual(arcs[0].args.slice(0,3),[100,150,5]);
  assert.deepEqual(arcs[1].args.slice(0,2),[400,37.5]);
  assert.equal(h.element('tracking-tracks').children[0].children[1].textContent,'<b>Track 1</b>');
  h.at(12);h.element('tracking-video').onseeked();
  assert.equal(h.calls.filter(item=>item.name==='arc').length,0,'missing markers are not interpolated');
  assert.equal(h.element('tracking-count').textContent,'0 на кадре / 2 выбрано');
  assert.equal(h.element('tracking-tracks').children[0].dataset.missing,'true');
  h.handlers.get('pagehide')();
}
async function trailsNeverBridgeGaps(){
  const h=harness();await h.input();h.metadata();h.element('tracking-trail').value='3';h.at(13);h.element('tracking-video').onseeked();
  const segments=h.calls.filter(item=>['moveTo','lineTo'].includes(item.name));
  assert.deepEqual(segments.map(item=>item.name),['moveTo','lineTo','moveTo']);
  assert.deepEqual(segments.map(item=>item.args[0]),[100,140,200]);
  h.element('tracking-none').onclick();assert.equal(h.calls.filter(item=>item.name==='arc').length,0);
  h.element('tracking-all').onclick();assert.equal(h.calls.filter(item=>item.name==='arc').length,1);
  h.element('tracking-visible').checked=false;h.element('tracking-visible').events.get('input')();
  assert.equal(h.calls.filter(item=>item.name==='arc').length,0);
  h.handlers.get('pagehide')();
}
async function clipOffsetAndExactMediaClock(){
  const h=harness();await h.input();h.metadata();h.at(10);
  assert.equal(h.element('tracking-video').currentTime,9/24,'original clip zero maps to source_frame_start');
  h.element('tracking-offset').value='2';h.element('tracking-offset').oninput();h.at(10);
  assert.equal(h.element('tracking-video').currentTime,7/24);
  h.frame(8/24);assert.equal(h.element('tracking-frame-value').textContent,'Кадр 11');
  h.handlers.get('vfx-tracking-source')({detail:{source:{...videoAsset,id:'render',name:'scene-render.mp4',fps:30}}});h.metadata();
  h.at(13);assert.equal(h.element('tracking-video').currentTime,1/30,'scene export uses actual source FPS and explicit offset');
  assert.match(h.element('tracking-warning').textContent,/FPS видео/);
  h.element('tracking-offset').value='0';h.element('tracking-offset').oninput();h.frame(.1);
  assert.equal(h.element('tracking-frame-value').textContent,'Кадр 13','30 FPS scene render frame 3 maps to scene frame 13 even with a 24 FPS tracking clip');
  assert.equal(h.calls.filter(item=>item.name==='arc').length,1);
  h.element('tracking-video').duration=.01;h.at(13);assert.match(h.element('tracking-error').textContent,/не соответствует/);
  h.element('tracking-panel').open=false;h.element('tracking-panel').events.get('toggle')();
  assert(h.element('tracking-video').paused);h.handlers.get('pagehide')();
}
async function staleLoadAndClear(){
  const h=harness(), pending=deferred();h.fetchHook=url=>url.endsWith('/old')?pending.promise:response(data);
  const old=h.input({...asset,id:'old',name:'old.json',url:'/api/v1/assets/old'});
  await h.input({...asset,id:'new',name:'new.json'});pending.resolve(response({...data,tracks:[]}));await old;
  assert.equal(h.element('tracking-name').textContent,'new.json');assert.equal(h.element('tracking-tracks').children.length,2);
  h.element('tracking-clear').onclick();await settle();
  assert.equal(h.element('tracking-tracks').children.length,0);assert.equal(h.events.at(-1).detail.asset,null);
  assert(h.element('tracking-frame').disabled);
  await h.input({...asset,url:'https://external.example/track'});
  assert(!h.requests.some(item=>item.url.includes('external.example')));assert.match(h.element('tracking-error').textContent,/Некорректный/);
  h.handlers.get('pagehide')();
}
async function blenderFootageOffsetMapsOriginalFrames(){
  const h=harness();
  h.fetchHook=()=>response({...data,fps:12,frame_start:101,frame_end:103,source_frame_start:93,
    tracks:[{id:'one',name:'Offset track',points:[{frame:101,x:.35,y:.35},{frame:103,x:.85,y:.85}]}]});
  await h.input(asset,{...videoAsset,fps:12});h.metadata();h.at(101);
  assert.equal(h.element('tracking-video').currentTime,8/12,'Blender footage offset 8 maps scene frame 101 to original video frame 8');
  h.element('tracking-video').onseeked();
  assert.equal(h.element('tracking-frame-value').textContent,'Кадр 101');
  assert.deepEqual(h.calls.find(item=>item.name==='arc').args.slice(0,2),[140,116.25]);
  h.frame(10/12);assert.equal(h.element('tracking-frame-value').textContent,'Кадр 103');
  h.handlers.get('pagehide')();
}
async function optionalVideoNeverChangesGeneration(){
  const h=harness(), preview={...videoAsset,id:'other',role:'editor_source',name:'preview.mp4'};
  h.fetchHook=(_,options)=>response(options.method==='POST'?preview:data);
  await h.input();h.metadata();const picker=h.element('tracking-video-file');picker.files=[{name:'preview.mp4'}];await picker.onchange({target:picker});
  assert.equal(h.requests.at(-1).options.body.fields.get('role'),'editor_source');
  assert.equal(h.element('tracking-video').src,'http://localhost:7866/api/v1/assets/clip');
  // The asset descriptor uses a unique ID but the fixture URL may be shared.
  assert.match(h.element('tracking-source-name').textContent,/preview.mp4/);
  h.handlers.get('vfx-tracking-source')({detail:{source:{...videoAsset,name:'new-source.mp4'}}});
  assert.match(h.element('tracking-source-name').textContent,/preview.mp4/);
  assert.equal(h.events.length,1,'preview video import does not dispatch anything beyond the startup request');
  h.element('tracking-current').onclick();assert.match(h.element('tracking-source-name').textContent,/new-source.mp4/);
  h.element('tracking-video').onerror();assert.match(h.element('tracking-warning').textContent,/Точки показаны отдельно/);
  h.handlers.get('pagehide')();
}
async function invalidMarkersAreRejected(){
  const h=harness();h.fetchHook=()=>response({...data,tracks:[{id:'one',name:'bad',points:[{frame:10,x:2,y:0}]}]});
  await h.input();assert.match(h.element('tracking-error').textContent,/координаты от 0 до 1/);
  assert.equal(h.element('tracking-tracks').children.length,0);assert(h.element('tracking-frame').disabled);
  h.handlers.get('pagehide')();
}
async function trackingUploadIsSeparate(){
  const h=harness();h.fetchHook=(_,options)=>response(options.method==='POST'?asset:data);
  const picker=h.element('tracking-file');picker.files=[{name:'clip-tracking.json'}];await picker.onchange({target:picker});
  assert.equal(h.requests[0].options.body.fields.get('role'),'tracking');
  assert.equal(h.events.length,2);assert.equal(h.events[1].type,'vfx-tracking-selected');assert.equal(h.events[1].detail.asset.id,'track');
  assert.equal(h.element('tracking-tracks').children.length,2);assert.equal(h.element('tracking-name').textContent,'clip-tracking.json');
  const requests=h.requests.length;await h.input(asset,null);assert.equal(h.requests.length,requests,'duplicate restored tracking input does not fetch the same immutable asset again');
  h.handlers.get('pagehide')();
}
async function manualUploadWinsRestoreDuringJsonRead(){
  const h=harness(), fresh={...asset,id:'fresh',name:'fresh.json',url:'/api/v1/assets/fresh'}, pending=deferred();
  let selected=asset,selectionRevision=0;
  h.dispatchHook=event=>{if(event.type==='vfx-tracking-selected'){selected=event.detail.asset;selectionRevision++;}};
  h.fetchHook=(url,options)=>options.method==='POST'?response(fresh):url.endsWith('/fresh')?pending.promise:response(data);
  const revisionBeforeRestore=selectionRevision;
  const picker=h.element('tracking-file');picker.files=[{name:'fresh.json'}];
  const upload=picker.onchange({target:picker});await settle();
  assert.equal(selected.id,'fresh','manual selection is committed after POST, before JSON GET completes');
  assert.equal(selectionRevision,1);
  const freshRequest=h.requests.find(item=>item.url.endsWith('/fresh'));
  assert(freshRequest);
  // This is the client's real restore rule: an explicit selection that arrives
  // during metadata restoration prevents the old saved asset from winning.
  await h.input(selectionRevision===revisionBeforeRestore?asset:selected,videoAsset);
  assert.equal(h.requests.filter(item=>item.url.endsWith('/fresh')).length,1,'restore repeating fresh selection reuses its pending JSON GET');
  assert.equal(freshRequest.options.signal.aborted,false);
  pending.resolve(response(data));await upload;
  assert.equal(h.element('tracking-name').textContent,'fresh.json');assert.equal(h.element('tracking-tracks').children.length,2);
  assert.equal(h.events.filter(event=>event.type==='vfx-tracking-selected').length,1);
  h.handlers.get('pagehide')();
}
async function failedManualJsonReadDoesNotDisplayOldTracks(){
  const h=harness(), fresh={...asset,id:'fresh',name:'fresh.json',url:'/api/v1/assets/fresh'};
  await h.input();assert.equal(h.element('tracking-tracks').children.length,2);
  h.fetchHook=(_,options)=>options.method==='POST'?response(fresh):{ok:false,json:async()=>({detail:'unavailable'})};
  const picker=h.element('tracking-file');picker.files=[{name:'fresh.json'}];await picker.onchange({target:picker});
  assert.equal(h.events.at(-1).detail.asset.id,'fresh','validated upload remains selected even if preview GET temporarily fails');
  assert.equal(h.element('tracking-name').textContent,'fresh.json');assert.equal(h.element('tracking-tracks').children.length,0);
  assert(h.element('tracking-frame').disabled);assert.match(h.element('tracking-error').textContent,/прочитать/);
  h.fetchHook=()=>response(data);await h.input(fresh);
  assert.equal(h.element('tracking-tracks').children.length,2,'retry can read the selected JSON after a temporary failure');
  h.handlers.get('pagehide')();
}
async function newerInputSupersedesManualJsonRead(){
  const h=harness(), pending=deferred(), fresh={...asset,id:'fresh',name:'fresh.json',url:'/api/v1/assets/fresh'}, newer={...asset,id:'newer',name:'newer.json',url:'/api/v1/assets/newer'};
  h.fetchHook=(url,options)=>options.method==='POST'?response(fresh):url.endsWith('/fresh')?pending.promise:response(data);
  const picker=h.element('tracking-file');picker.files=[{name:'fresh.json'}];const upload=picker.onchange({target:picker});await settle();
  const freshRequest=h.requests.find(item=>item.url.endsWith('/fresh'));
  await h.input(newer);assert.equal(freshRequest.options.signal.aborted,true);
  pending.resolve(response({...data,tracks:[]}));await upload;
  assert.equal(h.element('tracking-name').textContent,'newer.json');assert.equal(h.element('tracking-tracks').children.length,2);
  assert.equal(h.events.filter(event=>event.type==='vfx-tracking-selected').length,1,'superseded GET must not re-commit the earlier manual selection');
  h.handlers.get('pagehide')();
}
async function hiddenPageLoadsAndRedrawsOnReturn(){
  const h=harness({page:'studio'}); await h.input(); h.metadata(9/24);
  const video=h.element('tracking-video'), canvas=h.element('tracking-canvas');
  assert.equal(h.element('tracking-tracks').children.length,2,'Hidden tracking retains imported points');
  assert.equal(video.callback,undefined,'Hidden tracking must not start frame observation');
  await video.play(); assert(video.paused,'Hidden tracking must reject playback');
  const requests=h.requests.length;
  h.changePage('tracking');
  assert.equal(h.element('tracking-panel').open,true); assert.equal(canvas.width,400); assert.equal(canvas.height,300);
  assert.deepEqual(h.calls.find(item=>item.name==='arc').args.slice(0,2),[100,150],
    'Returning from a zero-size hidden canvas restores the correct coordinates');
  assert.equal(h.requests.length,requests,'Returning must not reload the immutable tracking JSON');
  assert.equal(h.events.length,1,'Page lifecycle must preserve the single startup source request');
  assert.equal(typeof video.callback,'function'); h.handlers.get('pagehide')();
}
async function leavingTrackingStopsPlaybackAndFrameObservation(){
  const h=harness({page:'tracking'}); await h.input(); h.metadata(9/24);
  const video=h.element('tracking-video'); await video.play(); assert.equal(video.paused,false);
  const staleCallback=video.callback; h.changePage('editor');
  assert.equal(video.paused,true); assert.equal(video.callback,null,'Leaving tracking cancels its pending frame callback');
  const calls=h.calls.length; staleCallback(0,{mediaTime:10/24});
  assert.equal(h.calls.length,calls,'A late frame callback must not redraw the hidden page');
  assert.equal(video.callback,null,'A late frame callback must not restart hidden observation');
  h.changePage('tracking');
  assert.equal(h.element('tracking-frame-value').textContent,'Кадр 10');
  assert.equal(typeof video.callback,'function'); assert(video.paused,'Returning must not resume playback automatically');
  assert.equal(h.element('tracking-tracks').children.length,2); h.handlers.get('pagehide')();
}
(async()=>{for(const test of [exactPointsAndLetterboxing,trailsNeverBridgeGaps,clipOffsetAndExactMediaClock,blenderFootageOffsetMapsOriginalFrames,staleLoadAndClear,optionalVideoNeverChangesGeneration,invalidMarkersAreRejected,trackingUploadIsSeparate,manualUploadWinsRestoreDuringJsonRead,failedManualJsonReadDoesNotDisplayOldTracks,newerInputSupersedesManualJsonRead,hiddenPageLoadsAndRedrawsOnReturn,leavingTrackingStopsPlaybackAndFrameObservation]){await test();console.log('PASS '+test.name);}})().catch(e=>{console.error(e);process.exitCode=1;});
