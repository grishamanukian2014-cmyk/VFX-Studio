'use strict';
// Real local background video checks. GET and ephemeral playback only.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.TEST_PLAYWRIGHT_PACKAGE || 'playwright');
const base=process.env.VFX_CLOUD_TEST_URL || 'http://127.0.0.1:8085';
if (!['127.0.0.1','localhost'].includes(new URL(base).hostname)) throw new Error('Owned loopback site required');
const output=path.resolve(process.argv[2] || 'D:/AI/VFXStudio/workflow-video-validation/hero-browser');
(async()=>{
  fs.mkdirSync(output,{recursive:true});
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const errors=[],writes=[],badHTTP=[],checks=[];
  const normal=await browser.newContext({viewport:{width:1440,height:1000},reducedMotion:'no-preference'});
  const page=await normal.newPage();
  function observe(value) {
    value.on('pageerror',error=>errors.push(error.message));
    value.on('request',request=>{if(!['GET','HEAD','OPTIONS'].includes(request.method())) writes.push(request.url());});
    value.on('response',response=>{if(response.status()>=400&&!response.url().endsWith('/auth/session')) badHTTP.push({url:response.url(),status:response.status()});});
  }
  observe(page);
  async function geometry(value) {
    return value.evaluate(()=>{
      const title=document.getElementById('home-title').getBoundingClientRect();
      const video=document.getElementById('hero-video').getBoundingClientRect();
      const intro=document.getElementById('hero-intro');
      const rect=value=>({left:value.left,top:value.top,right:value.right,bottom:value.bottom,width:value.width,height:value.height});
      return {title:rect(title),video:rect(video),contains:video.left<=title.left&&video.right>=title.right&&video.top<=title.top&&video.bottom>=title.bottom,
        title_color:getComputedStyle(document.getElementById('home-title')).color,
        overlay:getComputedStyle(intro,'::before').backgroundImage,
        video_fit:getComputedStyle(document.getElementById('hero-video')).objectFit,
        overflow:document.documentElement.scrollWidth>innerWidth};
    });
  }
  try {
    await page.goto(base+'/#/home');
    const video=page.locator('#hero-video'),toggle=page.locator('#hero-motion-toggle');
    await video.waitFor({state:'visible'});
    await page.waitForFunction(()=>{
      const video=document.getElementById('hero-video');return video.readyState>=2&&!video.paused&&video.currentTime>.2;
    });
    assert.equal(await video.evaluate(value=>!value.controls&&value.muted&&value.loop&&value.playsInline),true);
    const dimensions=await video.evaluate(value=>({width:value.videoWidth,height:value.videoHeight,duration:value.duration}));
    assert.ok(dimensions.duration>6&&dimensions.duration<7);
    const desktop=await geometry(page);
    assert.equal(desktop.contains,true);
    assert.equal(desktop.video_fit,'cover');
    assert.match(desktop.overlay,/linear-gradient/);
    assert.equal(desktop.title_color,'rgb(255, 255, 255)');
    assert.equal(desktop.overflow,false);
    checks.push('Lava video autoplays muted behind the entire headline; white text and gradient overlay remain above it');
    await toggle.click();await page.waitForFunction(()=>document.getElementById('hero-video').paused);
    const pausedAt=await video.evaluate(value=>value.currentTime);await page.waitForTimeout(250);
    assert.ok(Math.abs(await video.evaluate(value=>value.currentTime)-pausedAt)<.05);
    assert.equal(await toggle.getAttribute('aria-pressed'),'false');
    checks.push('Visible motion control pauses the background without native video controls');
    await page.screenshot({path:path.join(output,'hero-desktop.png'),fullPage:false});
    await toggle.click();await page.waitForFunction(()=>!document.getElementById('hero-video').paused);
    await page.locator('#workflow-demo').scrollIntoViewIfNeeded();
    await page.waitForFunction(()=>document.getElementById('hero-video').paused);
    await page.locator('#hero-intro').scrollIntoViewIfNeeded();
    await page.waitForFunction(()=>!document.getElementById('hero-video').paused);
    checks.push('Background pauses outside the viewport and resumes when its section returns');
    await page.setViewportSize({width:390,height:844});
    await page.evaluate(()=>window.scrollTo(0,0));
    await page.waitForFunction(()=>document.getElementById('hero-intro').classList.contains('has-hero-media'));
    const mobile=await geometry(page);
    assert.equal(mobile.contains,true);assert.equal(mobile.overflow,false);
    assert.equal(await toggle.isVisible(),true);
    await toggle.click();await page.waitForFunction(()=>document.getElementById('hero-video').paused);
    await page.screenshot({path:path.join(output,'hero-mobile.png'),fullPage:false});
    checks.push('390px hero keeps the headline inside its video backdrop with accessible CTA and pause button');
    const reduced=await browser.newContext({viewport:{width:1440,height:1000},reducedMotion:'reduce'});
    const reducedPage=await reduced.newPage();observe(reducedPage);
    await reducedPage.goto(base+'/#/home');
    const reducedVideo=reducedPage.locator('#hero-video');
    await reducedVideo.waitFor({state:'visible'});
    await reducedPage.waitForTimeout(350);
    assert.equal(await reducedVideo.evaluate(value=>value.paused&&!value.autoplay),true);
    await reducedPage.locator('#hero-motion-toggle').click();
    await reducedPage.waitForFunction(()=>!document.getElementById('hero-video').paused&&document.getElementById('hero-video').currentTime>.2);
    await reducedPage.locator('#hero-motion-toggle').click();
    await reducedPage.waitForFunction(()=>document.getElementById('hero-video').paused);
    checks.push('Reduced-motion preference suppresses autoplay until the viewer explicitly starts the clip');
    assert.deepEqual(errors,[]);assert.deepEqual(writes,[]);assert.deepEqual(badHTTP,[]);
    const report={status:'passed',scope:'Actual local MP4/background/browser; no accounts or published edits',checks,dimensions,desktop,mobile,javascript_errors:errors,unexpected_http_errors:badHTTP,mutations:writes};
    fs.writeFileSync(path.join(output,'hero-browser-report.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report));
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
