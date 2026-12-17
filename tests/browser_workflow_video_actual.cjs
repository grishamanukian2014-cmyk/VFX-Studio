'use strict';
// Real local background video and motion control; GET-only, no account or edits.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.TEST_PLAYWRIGHT_PACKAGE || 'playwright');
const base = process.env.VFX_CLOUD_TEST_URL || 'http://127.0.0.1:8085';
if (!['127.0.0.1', 'localhost'].includes(new URL(base).hostname)) throw new Error('Owned loopback site required');
const output = path.resolve(process.argv[2] || 'D:/AI/VFXStudio/workflow-video-validation/browser');
(async () => {
  fs.mkdirSync(output, {recursive: true});
  const browser = await chromium.launch({channel: 'msedge', headless: true});
  const context = await browser.newContext({viewport: {width: 1440, height: 1000}, reducedMotion: 'reduce'});
  const page = await context.newPage(), errors = [], badHTTP = [], writes = [], checks = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', response => {
    if (response.status() >= 400 && !response.url().endsWith('/auth/session'))
      badHTTP.push({url: response.url(), status: response.status()});
  });
  page.on('request', request => {
    if (!['GET', 'HEAD', 'OPTIONS'].includes(request.method())) writes.push({url: request.url(), method: request.method()});
  });
  try {
    await page.goto(base + '/#/home');
    const video = page.locator('#workflow-video');
    const toggle = page.locator('#workflow-motion-toggle');
    await video.waitFor({state: 'attached'});
    assert.equal(await page.evaluate(() => {
      const model = document.getElementById('model-showcase');
      const demo = document.getElementById('workflow-demo');
      const workspace = document.querySelector('.landing-workspace');
      return Boolean(model.compareDocumentPosition(demo) & Node.DOCUMENT_POSITION_FOLLOWING) &&
        Boolean(demo.compareDocumentPosition(workspace) & Node.DOCUMENT_POSITION_FOLLOWING);
    }), true);
    assert.equal(await video.evaluate(value => !value.controls && value.muted && value.loop && value.playsInline && value.paused), true);
    assert.equal(await video.getAttribute('preload'), 'none');
    assert.equal(await video.evaluate(value => getComputedStyle(value).objectFit), 'cover');
    assert.equal(await page.locator('#workflow-demo .workflow-film-bar').count(), 0);
    assert.equal(await page.locator('#workflow-demo a').count(), 0);
    checks.push('Detailed demonstration is a muted looping background between controls and workspaces, without a separate player');

    const range = await context.request.get(base + '/assets/vfx-workflow-demo.mp4', {headers: {Range: 'bytes=0-1023'}});
    assert.equal(range.status(), 206);
    assert.match(range.headers()['content-type'], /^video\/mp4(?:;|$)/);
    assert.match(range.headers()['content-range'], /^bytes 0-1023\/\d+$/);
    assert.equal((await range.body()).length, 1024);
    checks.push('Actual MP4 is served with the correct MIME and a 1024-byte partial range');

    await page.locator('#workflow-demo').scrollIntoViewIfNeeded();
    assert.equal(await video.evaluate(value => value.paused), true);
    await toggle.click();
    await page.waitForFunction(() => document.getElementById('workflow-video').readyState >= 1);
    const duration = await video.evaluate(value => value.duration);
    assert.ok(duration > 62 && duration < 64, 'Full supplied clip must remain longer than 62 seconds');
    const dimensions = await video.evaluate(value => ({width: value.videoWidth, height: value.videoHeight}));
    assert.ok(dimensions.width > 0 && dimensions.height > 0);
    assert.ok(Math.abs(dimensions.width / dimensions.height - 16 / 9) < .01);
    await page.waitForFunction(() => document.getElementById('workflow-video').currentTime > .25);
    await toggle.click();
    await page.waitForFunction(() => document.getElementById('workflow-video').paused);
    const pausedAt = await video.evaluate(value => value.currentTime);
    await page.waitForTimeout(200);
    assert.equal(await video.evaluate(value => value.paused), true);
    assert.ok(Math.abs((await video.evaluate(value => value.currentTime)) - pausedAt) < .05);
    checks.push('Reduced-motion stays paused until the user presses the motion control; full recording plays and pauses through that control');
    await page.locator('#workflow-demo').screenshot({path: path.join(output, 'workflow-desktop.png')});

    await page.setViewportSize({width: 390, height: 844});
    await page.locator('#workflow-demo').scrollIntoViewIfNeeded();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    const box = await video.boundingBox();
    assert.ok(box.width <= 390);
    assert.ok(box.height > 0);
    assert.equal(await video.evaluate(value => getComputedStyle(value).objectFit), 'cover');
    await page.locator('#workflow-demo').screenshot({path: path.join(output, 'workflow-mobile.png')});
    checks.push('390px layout keeps the cinematic background, readable text and motion control without horizontal overflow');
    assert.deepEqual(errors, []);
    assert.deepEqual(badHTTP, []);
    assert.deepEqual(writes, []);
    const report = {status: 'passed', scope: 'Actual local MP4/poster and browser decoding; no intercepted API or mutations',
      duration_seconds: duration, dimensions, range_status: range.status(), checks,
      javascript_errors: errors, unexpected_http_errors: badHTTP, mutations: writes};
    fs.writeFileSync(path.join(output, 'workflow-browser-report.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
