(() => {
  'use strict';
  let theme = 'light';
  try { theme = localStorage.getItem('vfx-theme') === 'dark' ? 'dark' : 'light'; } catch (_) {}
  document.documentElement.dataset.theme = theme;
  document.addEventListener('DOMContentLoaded', () => {
    const host = document.querySelector('.header-right') || document.querySelector('.topbar');
    if (!host) return;
    const button = document.createElement('button');
    button.className = 'quiet'; button.type = 'button'; button.id = 'theme-toggle';
    const update = () => {
      button.textContent = theme === 'light' ? '☾ Тёмная тема' : '☀ Светлая тема';
      button.setAttribute('aria-label', button.textContent);
    };
    update(); host.append(button);
    button.addEventListener('click', () => {
      theme = theme === 'light' ? 'dark' : 'light';
      document.documentElement.dataset.theme = theme;
      try { localStorage.setItem('vfx-theme', theme); } catch (_) {}
      update();
    });
  });
})();
