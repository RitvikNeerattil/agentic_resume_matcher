'use strict';
(() => {
  const api = window.shortlistSettings;
  const $ = (id) => document.getElementById(id);
  const form = $('form');
  const apiUrl = $('apiUrl');
  const secret = $('secret');
  const status = $('status');
  const buttons = ['test', 'save', 'cancel'].map($);
  let hasSecret = false;

  function show(kind, message) {
    status.className = `status ${kind}`;
    status.textContent = message;
  }

  function busy(value) {
    for (const button of buttons) button.disabled = value;
  }

  function input() {
    return { apiUrl: apiUrl.value.trim(), secret: secret.value.trim() };
  }

  async function run(kind, action) {
    busy(true);
    show('pending', kind === 'test' ? 'Testing…' : 'Saving and restarting…');
    try {
      const result = await action(input());
      show(result.ok ? 'ok' : 'error', result.message);
      return result;
    } catch {
      show('error', 'Something went wrong. Try again.');
      return { ok: false };
    } finally {
      busy(false);
    }
  }

  $('reveal').addEventListener('click', (event) => {
    const visible = secret.type === 'text';
    secret.type = visible ? 'password' : 'text';
    event.currentTarget.textContent = visible ? 'Show' : 'Hide';
    event.currentTarget.setAttribute('aria-pressed', String(!visible));
  });
  $('test').addEventListener('click', () => run('test', api.test));
  $('cancel').addEventListener('click', () => api.close());
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    run('save', api.save);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') api.close();
  });

  api.get().then((current) => {
    apiUrl.value = current.apiUrl || current.defaultApiUrl;
    hasSecret = !!current.hasSecret;
    if (hasSecret) {
      secret.placeholder = 'Saved. Leave blank to keep it.';
      $('secretHint').textContent = 'A secret is saved. Enter a new one only to replace it.';
    }
    if (new URLSearchParams(location.search).has('firstRun')) {
      $('intro').textContent = 'Enter the matching API details to get started. You can change them later from File › Settings.';
    }
    if (current.storage && !current.storage.available) {
      show('error', current.storage.message);
    }
    (hasSecret ? apiUrl : secret).focus();
  });
})();
