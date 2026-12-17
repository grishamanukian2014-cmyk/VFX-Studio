'use strict';
// Real isolated Studio API + SQLite + native text tokenizer. This check never
// starts Ollama inference or a video-generation job and uses no HTTP fixtures.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const base = process.argv[2];
if (!base || !/^http:\/\/127\.0\.0\.1:\d+$/.test(base)) throw new Error('Pass the explicitly isolated test server URL');
const output = path.resolve(process.argv[3] || '../../work/director-validation/browser-actual');
fs.mkdirSync(output, { recursive: true });
(async () => {
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  const context = await browser.newContext({ viewport: { width: 1420, height: 1050 }, reducedMotion: 'reduce' });
  const page = await context.newPage(), errors = [], submissions = [];
  const report = { scope: 'Real isolated Studio API, SQLite revisions and actual native tokenizer; no mocked requests and no AI/video inference', checks: [], errors, generationSubmissions: submissions };
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', request => {
    const url = new URL(request.url());
    if (request.method() === 'POST' && (/\/plans\/[a-f0-9]+\/run$/.test(url.pathname) || url.pathname === '/api/v1/jobs')) submissions.push(url.pathname);
  });
  try {
    await page.goto(base + '/');
    await page.locator('a[href="/director.html"]').click();
    await page.waitForURL('**/director.html');
    await page.waitForFunction(() => !document.getElementById('planner-status').textContent.includes('Проверка'));
    assert.equal(await page.locator('#planner').inputValue(), 'manual');
    const script = '  СЦЕНА 1.\nГерой теряет меч.\n\nФЛЕШБЭК: у героя ещё есть меч.  ';
    await page.locator('#project-title').fill('Проверка режиссёрского проекта');
    await page.locator('#project-script').fill(script);
    await page.locator('#project-world').fill('Две луны над тихим лесом.');
    await page.locator('#project-style').fill('Реалистичный мягкий свет.');
    await page.locator('#add-entity').click();
    await page.locator('.entity-heading input').fill('Герой');
    await page.locator('.entity-card textarea').first().fill('Синий плащ.');
    await page.locator('#shot-entities input').check();
    await page.locator('#shot-title').fill('Взгляд на лес');
    await page.locator('#shot-time').fill('4');
    await page.locator('#shot-brief').fill('Герой оглядывается на лес.');
    await page.locator('#save-project').click();
    await page.waitForFunction(() => !document.getElementById('save-project').disabled && document.getElementById('notice').textContent.includes('сохранены'));
    let draft = await page.evaluate(() => JSON.parse(localStorage.getItem('vfx-studio-director-draft-v1')));
    report.projectId = draft.projectId;
    const first = await (await context.request.get(base + '/api/v1/projects/' + draft.projectId)).json();
    assert.equal(first.revision.document.script, script);
    assert.equal(first.revision.document.entities[0].name, 'Герой');
    assert.equal(first.revision.document.shots[0].entity_ids.length, 1);
    report.checks.push('Main application link opens director page; real SQLite stores raw screenplay, entities and shot selection');
    await page.reload();
    await page.waitForFunction(() => !document.getElementById('planner-status').textContent.includes('Проверка'));
    assert.equal(await page.locator('#project-script').inputValue(), script);
    const secondPage = await context.newPage();
    await secondPage.goto(base + '/director.html');
    await secondPage.waitForFunction(() => !document.getElementById('planner-status').textContent.includes('Проверка'));
    await page.locator('#project-style').fill('Реалистичный тёплый свет.');
    await page.locator('#save-project').click();
    await page.waitForFunction(() => !document.getElementById('save-project').disabled && document.getElementById('notice').textContent.includes('сохранены'));
    await secondPage.locator('#project-style').fill('Несохранённая конкурентная правка.');
    await secondPage.locator('#save-project').click();
    await secondPage.waitForFunction(() => !document.getElementById('save-project').disabled && document.getElementById('notice').classList.contains('error'));
    assert.equal(await secondPage.locator('#project-style').inputValue(), 'Несохранённая конкурентная правка.');
    const history = await (await context.request.get(base + '/api/v1/projects/' + draft.projectId + '/revisions')).json();
    assert.equal(history.length, 2);
    await secondPage.close();
    report.checks.push('Browser reload restores draft; concurrent tab gets real revision conflict without losing its text');
    await page.locator('details').filter({ has: page.locator('#setting-steps') }).locator('summary').first().click();
    for (const [id, value] of Object.entries({ 'setting-steps': '1', 'setting-guidance': '1', 'setting-width': '32', 'setting-height': '32', 'setting-frames': '1' })) await page.locator('#' + id).fill(value);
    await page.locator('#prepare-plan').click();
    await page.waitForFunction(() => !document.getElementById('save-project').disabled && !document.getElementById('plan-output').hidden, null, { timeout: 60000 });
    assert.equal(await page.locator('#run-plan').isDisabled(), false);
    assert.match(await page.locator('#plan-label').textContent(), /Ручной план/);
    assert.match(await page.locator('#plan-label').textContent(), /T5 \d+\/512/);
    assert.match(await page.locator('#plan-prompt').textContent(), /Синий плащ/);
    draft = await page.evaluate(() => JSON.parse(localStorage.getItem('vfx-studio-director-draft-v1')));
    const plans = await (await context.request.get(base + '/api/v1/projects/' + draft.projectId + '/plans')).json();
    report.plan = plans[0];
    report.checks.push('Real compiler stores immutable manual plan; actual native T5 tokenizer checked budget before video generation');
    await page.locator('#project-script').fill(script + '\nУточнение автора.');
    assert.equal(await page.locator('#run-plan').isDisabled(), true);
    report.checks.push('New author edit invalidates old plan before execution');
    for (const viewport of [{ width: 1420, height: 1050 }, { width: 390, height: 844 }]) {
      await page.setViewportSize(viewport);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.screenshot({ path: path.join(output, 'director-real-' + viewport.width + '.png'), fullPage: true });
    }
    assert.deepEqual(submissions, []);
    assert.deepEqual(errors, []);
    report.status = 'passed';
  } catch (error) { report.status = 'failed'; report.error = error.message; throw error; }
  finally {
    fs.writeFileSync(path.join(output, 'director-real-api-report.json'), JSON.stringify(report, null, 2));
    await context.close(); await browser.close();
  }
  console.log(JSON.stringify({ ...report, plan: report.plan ? 'saved native plan; see report JSON' : null }, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; });
