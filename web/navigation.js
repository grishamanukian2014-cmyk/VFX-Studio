(() => {
  'use strict';

  // Pages remain mounted so uploads, project data and running jobs keep their state.
  const pageNames = {
    studio: 'Студия генерации',
    edges: 'Создание контуров',
    editor: 'Видеоредактор',
    blender: 'Blender',
    tracking: 'Трекинг',
    history: 'История',
    engine: 'Движок',
    settings: 'Параметры',
    help: 'Справка и о программе'
  };
  const legacyPages = {
    '#workspace': 'studio',
    '#edge-studio': 'edges',
    '#video-editor': 'editor',
    '#blender-live': 'blender',
    '#tracking-panel': 'tracking',
    '#history': 'history',
    '#engine': 'engine',
    '#resources': 'settings',
    '#model-memory-settings': 'settings'
  };
  const mediaByPage = {
    studio: ['output'],
    editor: ['edit-video', 'edit-result-video'],
    tracking: ['tracking-video']
  };
  const pages = Array.from(document.querySelectorAll('[data-page]'));
  const links = Array.from(document.querySelectorAll('a[data-view]'));
  const scrollPositions = new Map();
  let currentPage = null;

  function isPage(page) {
    return typeof page === 'string' && Object.prototype.hasOwnProperty.call(pageNames, page);
  }

  function parseHash(hash) {
    if (Object.prototype.hasOwnProperty.call(legacyPages, hash)) return legacyPages[hash];
    const page = hash.startsWith('#/') ? hash.slice(2) : '';
    return isPage(page) ? page : null;
  }

  function writeHash(page, replace) {
    const hash = '#/' + page;
    if (window.location.hash === hash) return;
    // Preserve any browser history state belonging to the application.
    window.history[replace ? 'replaceState' : 'pushState'](window.history.state, '', hash);
  }

  function showPage(page, focusHeading) {
    if (page === currentPage) return;
    const previous = currentPage;
    if (previous !== null) {
      scrollPositions.set(previous, { x: window.scrollX || 0, y: window.scrollY || 0 });
      for (const id of mediaByPage[previous] || []) {
        const video = document.getElementById(id);
        if (video && !video.paused) video.pause();
      }
    }
    currentPage = page;
    for (const element of pages) element.hidden = element.dataset.page !== page;
    for (const link of links) {
      const active = link.dataset.view === page;
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    document.body.dataset.page = page;
    document.title = 'VFX Studio';

    if (previous !== null && typeof window.scrollTo === 'function') {
      const position = scrollPositions.get(page) || { x: 0, y: 0 };
      window.scrollTo(position.x, position.y);
    }
    if (focusHeading) {
      const active = pages.find(element => element.dataset.page === page);
      const heading = active && (active.querySelector('[data-page-heading]') || active.querySelector('h1, h2') || active);
      if (heading) {
        if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
        heading.focus({ preventScroll: true });
      }
    }
    window.dispatchEvent(new CustomEvent('vfx-page-changed', { detail: { page, previous } }));
  }

  function navigate(page, options = {}) {
    const valid = isPage(page);
    const target = valid ? page : 'studio';
    writeHash(target, !valid || !!options.replace);
    // Programmatic navigation can follow an upload; it must not take input focus.
    showPage(target, false);
  }

  function followHash(focusHeading) {
    const page = parseHash(window.location.hash) || 'studio';
    writeHash(page, true);
    showPage(page, focusHeading);
  }

  document.addEventListener('click', event => {
    if (event.defaultPrevented || (event.button !== undefined && event.button !== 0) ||
        event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const target = event.target && (event.target.closest ? event.target : event.target.parentElement);
    const link = target && target.closest('a[href]');
    if (!link || link.hasAttribute('download') || (link.target && link.target !== '_self')) return;
    const href = link.getAttribute('href') || '';
    if (!link.hasAttribute('data-view') && !href.startsWith('#/') &&
        !Object.prototype.hasOwnProperty.call(legacyPages, href)) return;
    const requestedPage = link.dataset.view || parseHash(href);
    const valid = isPage(requestedPage);
    const page = valid ? requestedPage : 'studio';
    event.preventDefault();
    writeHash(page, !valid);
    showPage(page, true);
  });

  window.addEventListener('hashchange', () => followHash(true));
  window.addEventListener('vfx-navigate', event => {
    if (event.detail) navigate(event.detail.page, { replace: !!event.detail.replace });
  });
  window.VFXNavigation = Object.freeze({
    navigate,
    get page() { return currentPage; }
  });
  followHash(false);
})();
