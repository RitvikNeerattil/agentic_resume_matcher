'use strict';
// Settings validation and the "Test connection" check. Mirrors the rules in
// web/config/environment.mjs so the embedded server never starts with values it
// would reject.

const DEFAULT_API_URL = 'http://127.0.0.1:8000';

function validateApiUrl(value) {
  let url;
  try {
    url = new URL(String(value || '').trim());
  } catch {
    throw new Error('Enter an absolute URL such as http://127.0.0.1:8000.');
  }
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    url.pathname !== '/'
  ) {
    throw new Error('Use an http(s) origin with no path, query, fragment or credentials.');
  }
  return url.origin;
}

function validateSecret(secret) {
  if (
    typeof secret !== 'string' ||
    secret.length < 32 ||
    secret.length > 512 ||
    /[\r\n]/.test(secret) ||
    /replace|random-secret|same-random-secret/i.test(secret)
  ) {
    throw new Error('The API secret must be the API_SECRET from your .env file (at least 32 characters).');
  }
  return secret;
}

async function testConnection(origin, secret, fetchImpl = fetch) {
  const session = require('node:crypto').randomBytes(32).toString('hex');
  let health;
  try {
    health = await fetchImpl(`${origin}/health`, {
      cache: 'no-store',
      redirect: 'error',
      signal: AbortSignal.timeout(5000),
    });
  } catch {
    return { ok: false, message: `Could not reach ${origin}. Is the API running?` };
  }
  if (!health.ok) {
    return {
      ok: false,
      message: `The API answered /health with HTTP ${health.status}. Check that Redis is running.`,
    };
  }
  if (!secret) return { ok: false, message: 'The API is reachable. Enter the API secret to finish.' };
  let catalog;
  try {
    catalog = await fetchImpl(`${origin}/catalog`, {
      headers: { Authorization: `Bearer ${secret}`, 'X-Session-Token': session },
      cache: 'no-store',
      redirect: 'error',
      signal: AbortSignal.timeout(5000),
    });
  } catch {
    return { ok: false, message: 'The API stopped responding during the check.' };
  }
  if (catalog.status === 401 || catalog.status === 403) {
    return { ok: false, message: 'The API is reachable, but it rejected this secret.' };
  }
  if (!catalog.ok) return { ok: false, message: `The API answered HTTP ${catalog.status}.` };
  let mode = '';
  try {
    const body = await catalog.json();
    if (body && typeof body.mode === 'string') mode = ` (${body.mode} mode)`;
  } catch {
    /* the catalog shape is not needed for the check */
  }
  return { ok: true, message: `Connected${mode}.` };
}

module.exports = { DEFAULT_API_URL, validateApiUrl, validateSecret, testConnection };
