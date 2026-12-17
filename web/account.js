(() => {
  'use strict';
  const form = document.getElementById('account-form');
  if (!form) return;
  const message = document.getElementById('account-message');
  const details = document.getElementById('account-details');
  const logout = document.getElementById('account-logout');
  const submit = form.querySelector('button[type=submit]');
  async function request(path = '', body) {
    const response = await fetch('/api/v1/account' + path, body === undefined
      ? {cache:'no-store'} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Не удалось связать аккаунт.');
    return data;
  }
  function show(data) {
    form.hidden = data.connected; logout.hidden = !data.connected;
    document.getElementById('account-site').href = data.server + '/#/account';
    document.getElementById('account-server').textContent = data.server;
    details.textContent = data.connected
      ? `${data.user.email} · Аккаунт VFX Studio подключён`
      : 'Аккаунт не подключён. Локальные проекты доступны без входа.';
  }
  form.addEventListener('submit', async event => {
    event.preventDefault(); submit.disabled = true; message.textContent = 'Входим…';
    const password = document.getElementById('account-password');
    try {
      show(await request('/login', {email:document.getElementById('account-email').value.trim(), password:password.value}));
      message.textContent = 'Аккаунт подключён до закрытия приложения.';
    } catch (error) { message.textContent = error.message; }
    finally { password.value = ''; submit.disabled = false; }
  });
  logout.addEventListener('click', async () => {
    logout.disabled = true;
    try { show(await request('/logout', {})); message.textContent = 'Аккаунт отключён.'; }
    catch (error) {
      message.textContent = error.message + ' Локальная сессия очищена.';
      try { show(await request()); } catch (_) {}
    } finally { logout.disabled = false; }
  });
  request().then(show).catch(error => { message.textContent = error.message; });
})();
