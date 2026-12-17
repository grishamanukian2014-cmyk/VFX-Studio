'use strict';
// Actual local UI/media checks. No account, inference or publishing operations.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.TEST_PLAYWRIGHT_PACKAGE || 'playwright');
const base = process.env.VFX_CLOUD_TEST_URL || 'http://127.0.0.1:8085';
if (!['127.0.0.1','localhost'].includes(new URL(base).hostname)) throw new Error('Owned loopback site required');
const output = path.resolve(process.argv[2] || 'D:/AI/VFXStudio/control-example-validation');
(async () => {
  fs.mkdirSync(output,{recursive:true});
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const page=await browser.newPage({viewport:{width:1440,height:1000},reducedMotion:'reduce'});
  const errors=[],writes=[],checks=[];
  page.on('pageerror',error=>errors.push(error.message));
  page.on('request',request=>{if(!['GET','HEAD','OPTIONS'].includes(request.method())) writes.push(request.url());});
  async function loaded(kind) {
    await page.waitForFunction(value=>{
      const image=document.getElementById('control-example-image');
      return image.complete && image.naturalWidth>0 && image.src.endsWith(`/vfx-control-${value}.png`);
    },kind);
    assert.equal(await page.locator('[data-control-screen]').getAttribute('data-control'),kind);
    assert.equal(await page.locator(`[data-control-tab="${kind}"]`).getAttribute('aria-selected'),'true');
    assert.equal(await page.locator('#control-example-image').evaluate(image=>getComputedStyle(image).objectFit),'contain');
    assert.equal(await page.locator('#control-example-image').evaluate(image=>getComputedStyle(image).filter),'none');
    return page.locator('#control-example-image').evaluate(image=>({width:image.naturalWidth,height:image.naturalHeight}));
  }
  try {
    await page.goto(base+'/#/home');
    await page.locator('#model-showcase').scrollIntoViewIfNeeded();
    assert.equal(await page.locator('[data-control-tab]').count(),4);
    const dimensions={source:await loaded('source')};
    assert.equal(await page.locator('#control-visual svg').count(),0);
    for (const kind of ['depth','edges','result']) {
      await page.locator(`[data-control-tab="${kind}"]`).click();
      dimensions[kind]=await loaded(kind);
    }
    checks.push('Four owner-supplied stills decode and switch independently without diagrams, filters or cropping');
    await page.locator('[data-control-tab="result"]').press('Home');await loaded('source');
    await page.locator('[data-control-tab="source"]').press('ArrowRight');await loaded('depth');
    await page.locator('[data-control-tab="depth"]').press('End');await loaded('result');
    await page.locator('[data-control-tab="result"]').press('ArrowRight');await loaded('source');
    assert.equal(await page.locator('[data-control-tab="source"]').evaluate(element=>element===document.activeElement),true);
    checks.push('Arrow keys, Home and End update focus and ARIA selection across all four examples');
    await page.screenshot({path:path.join(output,'control-examples-desktop.png'),fullPage:false});
    await page.setViewportSize({width:390,height:844});
    await page.locator('[data-control-tab="result"]').click();await loaded('result');
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await page.locator('#control-visual').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(output,'control-examples-mobile.png'),fullPage:false});
    checks.push('Result and four-tab menu fit a 390px viewport while preserving full image framing');
    assert.deepEqual(errors,[]);assert.deepEqual(writes,[]);
    const report={status:'passed',scope:'Actual local website and original PNG files; no inference or account writes',checks,dimensions,javascript_errors:errors,writes};
    fs.writeFileSync(path.join(output,'browser-report.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report));
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
