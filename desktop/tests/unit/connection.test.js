const test = require('node:test');
const assert = require('node:assert/strict');
const { validateApiUrl, validateSecret, testConnection } = require('../../src/connection');

const secret = 'a'.repeat(64);
const json = (status, body = {}) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

test('API URL must be a bare http(s) origin', () => {
  assert.equal(validateApiUrl('http://127.0.0.1:8000'), 'http://127.0.0.1:8000');
  assert.equal(validateApiUrl(' https://api.example.com/ '), 'https://api.example.com');
  for (const bad of ['', '127.0.0.1:8000', 'ftp://x', 'http://u:p@x', 'http://x/api', 'http://x/?a=1', 'http://x/#h']) {
    assert.throws(() => validateApiUrl(bad), undefined, bad);
  }
});

test('secret rules match the web server', () => {
  assert.equal(validateSecret(secret), secret);
  for (const bad of ['short', `${secret}\n`, 'replace-with-a-random-secret-value-1234567890', 42]) {
    assert.throws(() => validateSecret(bad));
  }
});

test('connection test reports each failure mode', async () => {
  const calls = [];
  const fetchOk = async (url, init) => {
    calls.push({ url, init });
    return url.endsWith('/health') ? json(200, { status: 'ok' }) : json(200, { mode: 'demo' });
  };
  assert.deepEqual(await testConnection('http://h', secret, fetchOk), { ok: true, message: 'Connected (demo mode).' });
  assert.equal(calls[1].init.headers.Authorization, `Bearer ${secret}`);
  assert.match(calls[1].init.headers['X-Session-Token'], /^[a-f0-9]{64}$/);

  const down = async () => {
    throw new TypeError('fetch failed');
  };
  assert.match((await testConnection('http://h', secret, down)).message, /Could not reach/);
  const unhealthy = async () => json(503);
  assert.match((await testConnection('http://h', secret, unhealthy)).message, /HTTP 503/);
  const rejected = async (url) => (url.endsWith('/health') ? json(200) : json(401));
  assert.match((await testConnection('http://h', secret, rejected)).message, /rejected this secret/);
  assert.equal((await testConnection('http://h', null, fetchOk)).ok, false);
});
