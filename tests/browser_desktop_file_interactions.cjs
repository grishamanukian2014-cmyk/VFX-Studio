'use strict';
// UI integration: mocked upload responses; no real assets or inference submitted.
const assert = require('node:assert/strict');
const {chromium} = require(process.env.TEST_PLAYWRIGHT_PACKAGE || 'playwright');
const base = process.env.VFX_DESKTOP_TEST_URL || 'http://127.0.0.1:7866';
if (!['localhost','127.0.0.1'].includes(new URL(base).hostname)) throw Error('Loopback app required');
(async () => {
  const browser = await chromium.launch({channel:'msedge',headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    const errors = [], uploads = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route('**/api/v1/assets', async route => {
      if (route.request().method() !== 'POST') return route.continue();
      uploads.push(route.request().postData());
      await route.fulfill({status:400,contentType:'application/json',body:JSON.stringify({detail:'Fixture upload: no actual file written'})});
    });
    await page.goto(base+'/#/studio');
    await page.locator('#viewer-empty[role=button]').waitFor();
    async function chooser(selector, keyboard = false) {
      const waiting = page.waitForEvent('filechooser');
      if (keyboard) { await page.locator(selector).focus(); await page.keyboard.press('Enter'); }
      else await page.locator(selector).click();
      await waiting;
    }
    async function drop(selector, names = ['test.mp4'], type = 'video/mp4') {
      const dt = await page.evaluateHandle(({names,type}) => {
        const transfer = new DataTransfer();
        for (const name of names) transfer.items.add(new File(['fixture'],name,{type}));
        return transfer;
      }, {names,type});
      await page.locator(selector).dispatchEvent('dragenter',{dataTransfer:dt});
      await page.locator(selector).dispatchEvent('drop',{dataTransfer:dt});
      await dt.dispose();
    }
    await chooser('#viewer-empty');
    await chooser('[data-role=source]', true);
    for (const role of ['source','mask','reference','end_frame','depth','edges']) {
      if (['depth','edges'].includes(role)) await page.locator(`[data-mode=${role}]`).click();
      const count = uploads.length;
      await drop(`[data-role=${role}]`, [role+(['reference','end_frame'].includes(role)?'.png':'.mp4')], ['reference','end_frame'].includes(role)?'image/png':'video/mp4');
      await page.waitForFunction(role => !document.querySelector(`[data-role=${role}]`).hasAttribute('aria-busy'),role);
      assert.equal(uploads.length,count+1,role+' uploaded exactly once');
      assert.ok(uploads.at(-1).includes(role),role+' passed to upload');
    }
    await page.locator('[data-mode=source]').click();
    const count = uploads.length;
    await drop('[data-role=source]',['bad.txt'],'text/plain');
    await drop('[data-role=source]',['a.mp4','b.mp4']);
    await drop('body',['misplaced.mp4']);
    assert.equal(uploads.length,count,'invalid/multiple/misplaced files are not uploaded');
    assert.equal(page.url(),base+'/#/studio','drop does not navigate away');
    await drop('#viewer-empty');
    await page.waitForFunction(() => !document.querySelector('[data-role=source]').hasAttribute('aria-busy'));
    assert.equal(uploads.length,count+1,'nested canvas drop uploaded once');
    await page.goto(base+'/#/editor');
    await chooser('#edit-empty');
    await drop('#edit-empty');
    await page.waitForTimeout(200);
    assert.equal(uploads.length,count+2,'nested editor drop uploaded once');
    await page.goto(base+'/#/edges');
    await chooser('.edge-toolbar > div');
    await drop('.edge-toolbar > div');
    await page.waitForTimeout(200);
    assert.equal(uploads.length,count+3,'contours accepts drop');
    await page.goto(base+'/#/tracking');
    await chooser('#tracking-name');
    await chooser('#tracking-source-name');
    assert.deepEqual(errors,[],'no JavaScript errors');
    console.log('PASS: click, keyboard, six material roles, nested drops, editor, contours, tracking, invalid formats and misplaced files');
  } finally { await browser.close(); }
})().catch(e => {console.error(e);process.exit(1);});
