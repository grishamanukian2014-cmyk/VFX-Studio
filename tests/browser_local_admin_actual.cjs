'use strict';
// Explicit local development mode: real HTTP, no account or published changes.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.TEST_PLAYWRIGHT_PACKAGE || 'playwright');
const base=process.env.VFX_CLOUD_TEST_URL || 'http://127.0.0.1:8085';
if (!['127.0.0.1','localhost'].includes(new URL(base).hostname)) throw new Error('Loopback site required');
const output=path.resolve(process.argv[2] || 'D:/AI/VFXStudio/local-admin-validation');
(async()=>{
  fs.mkdirSync(output,{recursive:true});
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1000}});
  const page=await context.newPage(),errors=[],writes=[],checks=[];
  page.on('pageerror',error=>errors.push(error.message));
  page.on('request',request=>{if(!['GET','HEAD','OPTIONS'].includes(request.method()))writes.push(new URL(request.url()).pathname);});
  try {
    await page.goto(base);
    await page.locator('#local-admin-button').waitFor({state:'visible'});
    assert.equal(await page.locator('#auth-dialog').evaluate(element=>element.open),false);
    await page.locator('#local-admin-button').click();
    await page.locator('#admin-branding').waitFor({state:'visible'});
    await page.waitForFunction(()=>document.getElementById('branding-name').value.length>0);
    assert.equal(await page.locator('#auth-dialog').evaluate(element=>element.open),false);
    assert.equal(await page.locator('#sign-in').isVisible(),true);
    assert.equal(await page.locator('#generate-button').isDisabled(),true);
    const cookies=await context.cookies();
    assert.equal(cookies.some(cookie=>cookie.name==='vfx_session'),false);
    assert.equal(cookies.some(cookie=>cookie.name==='vfx_local_admin' && cookie.httpOnly),true);
    checks.push('Admin button opens real branding controls without login or account creation');
    await page.reload();
    await page.waitForFunction(()=>!document.getElementById('admin-branding').hidden && document.getElementById('branding-name').value.length>0);
    assert.ok(await page.locator('.admin-plan-form').count()>0);
    checks.push('Development session restores after reload and loads real settings/plans');
    await page.screenshot({path:path.join(output,'local-admin-desktop.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await page.screenshot({path:path.join(output,'local-admin-mobile.png'),fullPage:true});
    assert.deepEqual(errors,[]);
    assert.deepEqual(writes,['/api/site/v1/auth/local-admin']);
    const report={status:'passed',scope:'Actual local development API/browser; only ephemeral admin grant, no accounts/published edits/payments/inference',checks,javascript_errors:errors,writes};
    fs.writeFileSync(path.join(output,'browser-report.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report));
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
