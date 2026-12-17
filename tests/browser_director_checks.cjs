'use strict';
// Browser contract test with an explicitly TEST-ONLY HTTP fixture. It does not
// run Ollama, a video model or a generated MP4. Real API tests are separate.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { chromium } = require('playwright');
const web = path.resolve(__dirname, '../web');
const output = path.resolve(process.argv[2] || '../../work/director-validation/browser');
fs.mkdirSync(output, { recursive: true });
const state = { projects: [], revisions: [], plans: [], requests: [], runs: 0, serial: 0,
  conflict: false, holdPlan: false, releasePlan: null, jobStatus: 'queued', releaseRequired: false };
const id = () => (++state.serial).toString(16).padStart(32, '0');
const json = (response, code, value) => { response.writeHead(code, { 'Content-Type': 'application/json' }); response.end(JSON.stringify(value)); };
const asset = { id: 'd'.repeat(32), name: '<img src=x onerror=alert(1)> depth', role: 'depth', width: 32, height: 32, fps: 16, frames: 1 };
function revision(project, document) {
  const result = { id: id(), project_id: project.id, parent_id: project.head_revision || null,
    sequence: state.revisions.filter(value => value.project_id === project.id).length + 1, created: Date.now() / 1000, document };
  state.revisions.push(result); project.head_revision = result.id; project.title = document.title;
  return result;
}
async function route(request, response) {
  const url = new URL(request.url, 'http://localhost');
  if (!url.pathname.startsWith('/api/v1/')) {
    const file = path.join(web, url.pathname.slice(1));
    if (!file.startsWith(web + path.sep) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { response.writeHead(404); response.end(); return; }
    response.writeHead(200, { 'Content-Type': file.endsWith('.js') ? 'text/javascript' : file.endsWith('.css') ? 'text/css' : file.endsWith('.html') ? 'text/html' : 'image/png' });
    response.end(fs.readFileSync(file)); return;
  }
  let raw = ''; for await (const chunk of request) raw += chunk;
  const body = raw ? JSON.parse(raw) : null;
  state.requests.push({ method: request.method, path: url.pathname, body });
  const api = url.pathname.slice('/api/v1'.length);
  if (api === '/director/status') return json(response, 200, { provider: 'ollama', available: false, service_available: false, models: [], error: state.releaseRequired ? 'TEST: Ollama unload failed' : 'TEST: Ollama is not installed', manual_available: true, release_required: state.releaseRequired, release_model: state.releaseRequired ? 'TEST-model' : null });
  if (api === '/director/release') { state.releaseRequired = false; return json(response, 200, { released: true }); }
  if (api === '/director/materials') return json(response, 200, [asset]);
  if (api === '/projects' && request.method === 'GET') return json(response, 200, state.projects);
  if (api === '/projects' && request.method === 'POST') {
    const project = { id: id(), title: body.document.title }; state.projects.push(project);
    return json(response, 201, revision(project, body.document));
  }
  const projectMatch = /^\/projects\/([a-f0-9]+)(.*)$/.exec(api);
  if (projectMatch) {
    const project = state.projects.find(value => value.id === projectMatch[1]);
    if (!project) return json(response, 404, { detail: 'Unknown test project' });
    const suffix = projectMatch[2];
    if (!suffix) return json(response, 200, { project, revision: state.revisions.find(value => value.id === project.head_revision) });
    if (suffix === '/revisions' && request.method === 'GET') return json(response, 200, state.revisions.filter(value => value.project_id === project.id).map(({ document, ...value }) => value).reverse());
    if (suffix === '/revisions' && request.method === 'POST') {
      if (state.conflict || body.parent_revision !== project.head_revision) return json(response, 409, { detail: 'TEST: project changed; reload its current revision' });
      return json(response, 201, revision(project, body.document));
    }
    if (suffix.startsWith('/revisions/')) return json(response, 200, state.revisions.find(value => value.id === suffix.split('/')[2]));
    if (suffix === '/plans' && request.method === 'POST') {
      const source = state.revisions.find(value => value.id === body.revision_id);
      const shot = source.document.shots.find(value => value.id === body.shot_id);
      const result = { id: id(), project_id: project.id, revision_id: source.id,
        plan: { spec: { prompt: 'TEST assembled prompt: ' + shot.brief }, planner: body.planner,
          shot_id: shot.id, warnings: ['TEST: native token budget not measured'], coverage: [{ kind: 'shape', status: 'not_evaluated' }] } };
      state.plans.push(result);
      if (state.holdPlan) await new Promise(resolve => { state.releasePlan = resolve; });
      return json(response, 201, result);
    }
    if (/^\/plans\/[a-f0-9]+\/run$/.test(suffix)) {
      state.runs += 1;
      return json(response, 202, { run: { id: id() }, job: { id: 'e'.repeat(32), status: 'queued', stage: 'TEST queued', progress: null } });
    }
    if (suffix === '/runs') return json(response, 200, []);
  }
  if (api.startsWith('/jobs/')) {
    if (api.endsWith('/cancel')) state.jobStatus = 'cancelled';
    return json(response, 200, { id: 'e'.repeat(32), status: state.jobStatus, stage: 'TEST job state', progress: null });
  }
  json(response, 404, { detail: 'Unknown TEST route' });
}
const server = http.createServer((request, response) => route(request, response).catch(error => json(response, 500, { detail: error.message })));
const savedRequests = () => state.requests.filter(value => value.method === 'POST' && /\/projects(?:\/[a-f0-9]+\/revisions)?$/.test(value.path));
async function waitIdle(page) { await page.waitForFunction(() => !document.getElementById('save-project').disabled); }
(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const base = 'http://127.0.0.1:' + server.address().port;
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  const context = await browser.newContext({ viewport: { width: 1420, height: 1050 }, reducedMotion: 'reduce' });
  const page = await context.newPage(), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const report = { scope: 'Actual Edge browser with TEST-ONLY HTTP protocol fixture; no AI/video inference', checks: [], viewports: [], errors };
  try {
    await page.goto(base + '/director.html');
    await page.waitForFunction(() => document.getElementById('planner-status').textContent.includes('недоступен'));
    assert.equal(state.requests.filter(value => value.method === 'POST').length, 0);
    assert.equal(await page.locator('#planner').inputValue(), 'manual');
    report.checks.push('No generation, planning or saving on initial page load; absent Ollama labelled honestly');
    const script = '  СЦЕНА 1\nГерой теряет меч.\n\n  ФЛЕШБЭК: меч ещё у него.  ';
    await page.locator('#project-title').fill('TEST director project');
    await page.locator('#project-script').fill(script);
    await page.locator('#project-world').fill('TEST world with two moons');
    await page.locator('#add-entity').click();
    await page.locator('.entity-heading input').fill('<img src=x onerror=alert(1)>');
    await page.locator('#shot-entities input').check();
    await page.locator('#shot-brief').fill('TEST hero turns toward the moon');
    await page.locator('#conditioning').selectOption('depth');
    await page.locator('#material-depth').selectOption(asset.id);
    await page.locator('#save-project').click(); await waitIdle(page);
    assert.equal(savedRequests().length, 1);
    assert.equal(savedRequests()[0].body.document.script, script);
    assert.equal(savedRequests()[0].body.document.shots[0].entity_ids.length, 1);
    assert.equal(await page.locator('#shot-entities img').count(), 0);
    assert.equal(await page.locator('#material-depth option').count(), 2);
    report.checks.push('Original screenplay whitespace retained; entities and managed asset IDs saved; untrusted labels escaped');
    await page.reload(); await page.waitForFunction(() => document.getElementById('planner-status').textContent.includes('недоступен'));
    assert.equal(await page.locator('#project-script').inputValue(), script);
    assert.equal(await page.locator('#material-depth').inputValue(), asset.id);
    assert.equal(savedRequests().length, 1);
    report.checks.push('Reload restores author draft, selected shot and materials without writes');
    await page.locator('#prepare-plan').click(); await waitIdle(page);
    await page.locator('#run-plan').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#run-plan').isDisabled(), false);
    assert.match(await page.locator('#plan-prompt').textContent(), /TEST hero turns/);
    assert.match(await page.locator('#plan-warnings').textContent(), /not measured/);
    assert.equal(state.runs, 0);
    await page.locator('#run-plan').click(); await waitIdle(page);
    assert.equal(state.runs, 1);
    await page.locator('#job-panel').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#job-video').isVisible(), false);
    await page.locator('#cancel-job').click();
    await page.waitForFunction(() => document.getElementById('cancel-job').disabled);
    report.checks.push('Explicit preparation previews exact prompt/coverage; explicit run only; actual server status/cancel polled with no fake video');
    await page.locator('#shot-brief').fill('TEST updated action');
    assert.equal(await page.locator('#run-plan').isDisabled(), true);
    assert.equal(await page.locator('#plan-output').isVisible(), false);
    state.conflict = true;
    const revisionCount = state.revisions.length;
    await page.locator('#save-project').click(); await waitIdle(page);
    assert.match(await page.locator('#notice').textContent(), /project changed/);
    assert.equal(state.revisions.length, revisionCount);
    assert.equal(await page.locator('#shot-brief').inputValue(), 'TEST updated action');
    state.conflict = false;
    report.checks.push('Edits invalidate stale plan; CAS conflict preserves current edited text');
    await page.locator('details').filter({ has: page.locator('#facts-json') }).locator('summary').first().click();
    await page.locator('#facts-json').fill('{bad JSON');
    const writeCount = savedRequests().length;
    await page.locator('#save-project').click(); await waitIdle(page);
    assert.match(await page.locator('#notice').textContent(), /JSON/);
    assert.equal(savedRequests().length, writeCount);
    await page.reload(); await page.waitForFunction(() => document.getElementById('planner-status').textContent.includes('недоступен'));
    assert.equal(await page.locator('#facts-json').inputValue(), '{bad JSON');
    await page.locator('details').filter({ has: page.locator('#facts-json') }).locator('summary').first().click();
    await page.locator('#facts-json').fill('[]');
    report.checks.push('Invalid advanced JSON blocks save and survives browser reload');
    state.holdPlan = true;
    await page.locator('#prepare-plan').click();
    await page.waitForFunction(() => document.getElementById('save-project').disabled);
    while (!state.releasePlan) await new Promise(resolve => setTimeout(resolve, 20));
    await page.locator('#shot-brief').fill('TEST edits during preparation');
    state.releasePlan(); state.holdPlan = false;
    await waitIdle(page);
    assert.equal(await page.locator('#run-plan').isDisabled(), true);
    assert.match(await page.locator('#notice').textContent(), /прежней версии/);
    report.checks.push('In-flight plan response cannot activate a plan after director edits');
    state.releaseRequired = true;
    await page.locator('#refresh-planner').click();
    await page.locator('#release-planner').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#run-plan').isDisabled(), true);
    await page.locator('#release-planner').click(); await waitIdle(page);
    assert.equal(await page.locator('#release-planner').isVisible(), false);
    assert.equal(state.requests.filter(value => value.path.endsWith('/director/release')).length, 1);
    report.checks.push('Failed Ollama release is visible and blocks generation; explicit retry calls real protocol endpoint');
    await page.locator('details').filter({ has: page.locator('#scene-json') }).locator('summary').first().click();
    await page.locator('#scene-json').fill('{"cameras":{}}');
    await page.locator('#scene-json').dispatchEvent('change');
    await page.reload(); await page.waitForFunction(() => document.getElementById('planner-status').textContent.includes('недоступен'));
    assert.equal(await page.locator('#scene-json').inputValue(), '{"cameras":{}}');
    await page.locator('details').filter({ has: page.locator('#scene-json') }).locator('summary').first().click();
    await page.locator('#scene-json').fill('null'); await page.locator('#scene-json').dispatchEvent('change');
    report.checks.push('Syntactically valid but schema-invalid scene draft can be restored and corrected without crashing');
    for (const viewport of [{ width: 1420, height: 1050 }, { width: 390, height: 844 }]) {
      await page.setViewportSize(viewport);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
      const screenshot = path.join(output, `director-${viewport.width}.png`);
      await page.screenshot({ path: screenshot, fullPage: true });
      report.viewports.push({ ...viewport, horizontalOverflow: false, screenshot });
    }
    assert.deepEqual(errors, []);
    report.status = 'passed';
  } finally {
    fs.writeFileSync(path.join(output, 'director-browser-report.json'), JSON.stringify(report, null, 2));
    if (state.releasePlan) state.releasePlan();
    await context.close(); await browser.close(); await new Promise(resolve => server.close(resolve));
  }
  console.log(JSON.stringify(report, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; server.close(); });
