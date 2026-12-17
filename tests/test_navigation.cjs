'use strict';
// Exercise browser-visible navigation using the actual script, mounted pages and
// a browser history that emits hashchange when Back/Forward traverses a URL.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const script = fs.readFileSync(path.join(__dirname, '../web/navigation.js'), 'utf8');
const pageIds = ['studio', 'edges', 'editor', 'blender', 'tracking', 'history', 'engine', 'settings'];
const names = ['Студия генерации', 'Создание контуров', 'Видеоредактор', 'Blender', 'Трекинг', 'История', 'Движок', 'Параметры'];

function harness(hash = '') {
  const events = [], headings = new Map(), wrappers = new Map(), links = new Map(), ids = new Map();
  const windowHandlers = new Map(), documentHandlers = new Map();
  const document = { title: '', activeElement: null };
  class Element {
    constructor(tag, attrs = {}) {
      this.tagName = tag.toUpperCase(); this.attrs = { ...attrs }; this.dataset = {};
      this.children = []; this.parentElement = null; this.hidden = false;
      this.value = ''; this.files = []; this.target = ''; this.focusCalls = [];
      this.classes = new Set();
      this.classList = { toggle: (name, active) => active ? this.classes.add(name) : this.classes.delete(name),
        contains: name => this.classes.has(name) };
      for (const [name, value] of Object.entries(attrs)) {
        if (name.startsWith('data-')) this.dataset[name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = value;
        if (name === 'id') ids.set(value, this);
      }
    }
    append(child) { child.parentElement = this; this.children.push(child); return child; }
    matches(selector) {
      return selector.split(',').some(part => {
        const match = part.trim().match(/^([a-z0-9]+)?(?:\[([^=\]]+)(?:="?([^"\]]*)"?)?\])?$/i);
        return !!match && (!match[1] || match[1].toUpperCase() === this.tagName) &&
          (!match[2] || (this.hasAttribute(match[2]) && (match[3] === undefined || this.getAttribute(match[2]) === match[3])));
      });
    }
    querySelectorAll(selector) {
      const result = [];
      for (const child of this.children) {
        if (child.matches(selector)) result.push(child);
        result.push(...child.querySelectorAll(selector));
      }
      return result;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    closest(selector) { return this.matches(selector) ? this : this.parentElement?.closest(selector) || null; }
    getAttribute(name) { return this.attrs[name] ?? null; }
    hasAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attrs, name); }
    setAttribute(name, value) { this.attrs[name] = String(value); }
    removeAttribute(name) { delete this.attrs[name]; }
    focus(options) { document.activeElement = this; this.focusCalls.push(options); }
  }
  document.body = new Element('body');
  document.querySelectorAll = selector => document.body.querySelectorAll(selector);
  document.getElementById = id => ids.get(id) || null;
  document.addEventListener = (type, handler) => {
    if (!documentHandlers.has(type)) documentHandlers.set(type, []);
    documentHandlers.get(type).push(handler);
  };
  const nav = document.body.append(new Element('nav'));
  for (const page of pageIds) {
    const link = nav.append(new Element('a', { 'data-view': page, href: '#/' + page }));
    link.append(new Element('span')); links.set(page, link);
    const wrapper = document.body.append(new Element('section', { 'data-page': page }));
    wrappers.set(page, wrapper);
    headings.set(page, wrapper.append(new Element('h1', { 'data-page-heading': '' })));
  }
  // Duplicate navigation surfaces both announce the current page.
  const duplicate = nav.append(new Element('a', { 'data-view': 'studio', href: '#/studio' }));
  const brand = nav.append(new Element('a', { href: '#/studio' }));
  const source = wrappers.get('studio').append(new Element('input', { id: 'source' }));
  source.files = [{ name: 'shot.mp4' }];
  const prompt = wrappers.get('studio').append(new Element('textarea', { id: 'prompt' }));
  prompt.value = 'Preserve the scene'; document.activeElement = prompt;
  const internal = wrappers.get('edges').append(new Element('div', { id: 'edge-result' })); internal.hidden = true;
  const videos = new Map();
  for (const [page, videoIds] of [['studio', ['output']], ['editor', ['edit-video', 'edit-result-video']], ['tracking', ['tracking-video']]]) {
    for (const id of videoIds) {
      const video = wrappers.get(page).append(new Element('video', { id }));
      video.paused = true; video.currentTime = 12; video.src = '/saved/' + id + '.mp4'; video.pauseCalls = 0;
      video.pause = () => { video.pauseCalls++; video.paused = true; };
      videos.set(id, video);
    }
  }
  const location = { hash, pathname: '/app', search: '?asset=keep' };
  let entries = [{ hash, state: { project: 'keep' } }], entry = 0;
  const emit = event => {
    events.push(event);
    for (const handler of windowHandlers.get(event.type) || []) handler(event);
    return true;
  };
  const history = {
    get state() { return entries[entry].state; },
    get length() { return entries.length; },
    pushState(state, _, url) { entries = entries.slice(0, entry + 1); entries.push({ hash: url, state }); entry++; location.hash = url; },
    replaceState(state, _, url) { entries[entry] = { hash: url, state }; location.hash = url; },
    back() { if (entry) { const old = location.hash; location.hash = entries[--entry].hash; if (old !== location.hash) emit({ type: 'hashchange' }); } },
    forward() { if (entry < entries.length - 1) { const old = location.hash; location.hash = entries[++entry].hash; if (old !== location.hash) emit({ type: 'hashchange' }); } }
  };
  const window = { location, history, scrollX: 0, scrollY: 0, scrollCalls: [],
    addEventListener(type, handler) { if (!windowHandlers.has(type)) windowHandlers.set(type, []); windowHandlers.get(type).push(handler); },
    dispatchEvent: emit,
    scrollTo(x, y) { this.scrollCalls.push([x, y]); this.scrollX = x; this.scrollY = y; }
  };
  class CustomEvent { constructor(type, options = {}) { this.type = type; this.detail = options.detail; } }
  const project = { id: 'saved-project', assets: source.files, prompt: prompt.value, job: { id: 'running', state: 'running' } };
  vm.runInNewContext(script, { window, document, location, history, CustomEvent, project,
    fetch() { throw new Error('Navigation must not request or cancel application jobs'); } });
  function click(target, modifiers = {}) {
    const event = { type: 'click', target, button: 0, detail: 1, defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; }, ...modifiers };
    for (const handler of documentHandlers.get('click') || []) handler(event);
    return event;
  }
  const pageEvents = () => events.filter(event => event.type === 'vfx-page-changed');
  const visible = () => [...wrappers].filter(([, element]) => !element.hidden).map(([page]) => page);
  return { window, document, history, location, events, pageEvents, visible, wrappers, headings, links, videos,
    duplicate, brand, prompt, source, internal, project, click, emit,
    changeHash(next) { location.hash = next; emit({ type: 'hashchange' }); }
  };
}

function initialRoutesAndAllDirectLinks() {
  for (const [index, page] of pageIds.entries()) {
    const h = harness('#/' + page);
    assert.deepEqual(h.visible(), [page]);
    assert.equal(h.window.VFXNavigation.page, page);
    assert.equal(h.document.body.dataset.page, page);
    assert.equal(h.document.title, names[index] + ' — VFX Studio AI');
    assert.equal(h.history.length, 1);
    assert.equal(h.document.activeElement, h.prompt, 'initial routing must not steal input focus');
    assert.equal(h.window.scrollCalls.length, 0);
    assert.equal(h.pageEvents().length, 1);
    assert.equal(h.pageEvents()[0].detail.page, page);
    assert.equal(h.pageEvents()[0].detail.previous, null);
    for (const [other, link] of h.links) {
      assert.equal(link.classList.contains('active'), other === page);
      assert.equal(link.getAttribute('aria-current'), other === page ? 'page' : null);
    }
  }
}

function clickingPagesAndBrowserHistory() {
  const h = harness();
  assert.equal(h.location.hash, '#/studio');
  assert.equal(h.history.length, 1, 'default route canonicalization replaces the initial entry');
  for (const page of pageIds.slice(1)) {
    const event = h.click(h.links.get(page).children[0]);
    assert(event.defaultPrevented);
    assert.deepEqual(h.visible(), [page]);
    assert.equal(h.location.hash, '#/' + page);
    assert.equal(h.document.activeElement, h.headings.get(page));
  }
  assert.equal(h.history.length, pageIds.length);
  for (const page of pageIds.slice(0, -1).reverse()) { h.history.back(); assert.deepEqual(h.visible(), [page]); }
  for (const page of pageIds.slice(1)) { h.history.forward(); assert.deepEqual(h.visible(), [page]); }
  assert.equal(h.location.pathname, '/app');
  assert.equal(h.location.search, '?asset=keep');
  assert.deepEqual(h.history.state, { project: 'keep' });
}

function invalidAndLegacyRoutes() {
  for (const invalid of ['#/missing', '#/constructor', '#/toString', '#/editor/extra', '#unknown']) {
    const h = harness(invalid);
    assert.deepEqual(h.visible(), ['studio']); assert.equal(h.location.hash, '#/studio');
    assert.equal(h.history.length, 1); assert.equal(h.pageEvents().length, 1);
  }
  for (const [hash, page] of [['#workspace', 'studio'], ['#edge-studio', 'edges'], ['#video-editor', 'editor'],
    ['#blender-live', 'blender'], ['#tracking-panel', 'tracking'], ['#history', 'history'], ['#engine', 'engine'],
    ['#resources', 'settings'], ['#model-memory-settings', 'settings']]) {
    const h = harness(hash);
    assert.deepEqual(h.visible(), [page]); assert.equal(h.location.hash, '#/' + page); assert.equal(h.history.length, 1);
  }
  const h = harness('#/editor'); h.changeHash('#/bad');
  assert.equal(h.location.hash, '#/studio'); assert.deepEqual(h.visible(), ['studio']);
  assert.equal(h.pageEvents().length, 2, 'invalid hash resolves once without a recursive route event');
  h.links.get('tracking').setAttribute('href', '#tracking-panel');
  h.click(h.links.get('tracking')); assert.equal(h.location.hash, '#/tracking');
}

function eventApiAndIdempotence() {
  const h = harness();
  h.window.VFXNavigation.navigate('edges');
  assert.deepEqual(h.visible(), ['edges']); assert.equal(h.location.hash, '#/edges');
  assert.equal(h.document.activeElement, h.prompt, 'programmatic upload navigation does not steal focus');
  assert.equal(h.pageEvents().at(-1).detail.previous, 'studio');
  const eventCount = h.pageEvents().length, entries = h.history.length;
  h.window.scrollY = 217;
  h.window.VFXNavigation.navigate('edges'); h.emit({ type: 'vfx-navigate', detail: { page: 'edges' } });
  h.click(h.links.get('edges')); h.changeHash('#/edges');
  assert.equal(h.pageEvents().length, eventCount); assert.equal(h.history.length, entries);
  assert.equal(h.window.scrollY, 217); assert.equal(h.headings.get('edges').focusCalls.length, 0);
  h.emit({ type: 'vfx-navigate', detail: { page: 'editor' } });
  assert.deepEqual(h.visible(), ['editor']); assert.equal(h.history.length, entries + 1);
  h.window.VFXNavigation.navigate('engine', { replace: true });
  assert.deepEqual(h.visible(), ['engine']); assert.equal(h.history.length, entries + 1);
  h.window.VFXNavigation.navigate('unknown');
  assert.deepEqual(h.visible(), ['studio']); assert.equal(h.history.length, entries + 1);
}

function accessibleKeyboardAndModifiedLinks() {
  const h = harness();
  h.click(h.links.get('tracking'), { detail: 0 }); // Enter activates an anchor with a click event.
  assert.equal(h.headings.get('tracking').getAttribute('tabindex'), '-1');
  assert.equal(h.document.activeElement, h.headings.get('tracking'));
  assert.equal(h.headings.get('tracking').focusCalls.at(-1).preventScroll, true);
  assert.equal(h.links.get('tracking').getAttribute('aria-current'), 'page');
  assert.equal(h.duplicate.getAttribute('aria-current'), null);
  for (const modifiers of [{ ctrlKey: true }, { metaKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }, { defaultPrevented: true }]) {
    const event = h.click(h.links.get('blender'), modifiers);
    assert.equal(event.defaultPrevented, !!modifiers.defaultPrevented);
    assert.deepEqual(h.visible(), ['tracking']);
  }
  h.links.get('engine').target = '_blank';
  assert.equal(h.click(h.links.get('engine')).defaultPrevented, false);
  h.click(h.brand);
  assert.deepEqual(h.visible(), ['studio']);
  assert.equal(h.duplicate.getAttribute('aria-current'), 'page');
  assert.equal(h.links.get('studio').getAttribute('aria-current'), 'page');
}

function mountedStateAndPageScrollArePreserved() {
  const h = harness(), originalWrapper = h.wrappers.get('studio'), originalFiles = h.source.files;
  h.prompt.value = 'Keep this unsaved edit'; h.window.scrollY = 451;
  h.window.VFXNavigation.navigate('edges'); h.window.scrollY = 92;
  h.window.VFXNavigation.navigate('studio');
  assert.equal(h.window.scrollY, 451);
  assert.equal(h.wrappers.get('studio'), originalWrapper);
  assert.equal(h.prompt.value, 'Keep this unsaved edit');
  assert.equal(h.source.files, originalFiles);
  assert.equal(h.internal.hidden, true, 'routing must preserve internal panel visibility');
  assert.equal(h.project.job.state, 'running'); assert.equal(h.project.assets, originalFiles);
  h.window.VFXNavigation.navigate('edges'); assert.equal(h.window.scrollY, 92);
  assert.equal(h.videos.get('output').currentTime, 12); assert.equal(h.videos.get('output').src, '/saved/output.mp4');
  assert(h.events.every(event => event.type === 'vfx-page-changed'), 'routing emits no job or project mutation events');
}

function onlyLeavingPagePlaybackPauses() {
  const h = harness();
  for (const video of h.videos.values()) video.paused = false;
  h.window.VFXNavigation.navigate('studio');
  assert.equal(h.videos.get('output').pauseCalls, 0, 'same route does not alter playback');
  h.window.VFXNavigation.navigate('edges');
  assert.equal(h.videos.get('output').pauseCalls, 1);
  for (const id of ['edit-video', 'edit-result-video', 'tracking-video']) assert.equal(h.videos.get(id).pauseCalls, 0);
  h.window.VFXNavigation.navigate('editor'); h.window.VFXNavigation.navigate('blender');
  assert.equal(h.videos.get('edit-video').pauseCalls, 1); assert.equal(h.videos.get('edit-result-video').pauseCalls, 1);
  assert.equal(h.videos.get('tracking-video').pauseCalls, 0);
  h.window.VFXNavigation.navigate('tracking'); h.history.back();
  assert.equal(h.videos.get('tracking-video').pauseCalls, 1);
  assert.equal(h.project.job.state, 'running');
}

function settingsPageOwnsControls() {
  const html=fs.readFileSync(path.join(__dirname,'../web/index.html'),'utf8');
  const engine=html.indexOf('data-page="engine"'), settings=html.indexOf('data-page="settings"');
  assert(engine>=0 && settings>engine);
  assert(!html.slice(engine,settings).includes('id="resources"'),'Engine page only contains installation status');
  const page=html.slice(settings,html.indexOf('</main>',settings));
  assert(page.includes('id="resources"'),'Resource controls belong to Parameters');
  assert(page.includes('id="model-memory-settings"'),'Model memory belongs to Parameters');
  assert.match(page,/<input id="cpu_offload"[^>]*checked[^>]*disabled/,'CPU offload defaults on until model capability is known');
  assert.match(page,/<p[^>]*id="cpu-offload-warning"[^>]*hidden/,'Offload warning starts hidden');
  assert.match(html,/<a[^>]*data-view="settings"[^>]*href="#\/settings"/);
  for(const id of ['resources','cpu_offload','cpu-offload-warning'])
    assert.equal((html.match(new RegExp('id="'+id+'"','g')) || []).length,1,'Settings controls have one stable identity');
}

for (const test of [settingsPageOwnsControls, initialRoutesAndAllDirectLinks, clickingPagesAndBrowserHistory, invalidAndLegacyRoutes,
  eventApiAndIdempotence, accessibleKeyboardAndModifiedLinks, mountedStateAndPageScrollArePreserved, onlyLeavingPagePlaybackPauses]) {
  test(); console.log('PASS ' + test.name);
}
