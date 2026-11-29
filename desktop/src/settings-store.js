'use strict';
// Persists the API URL in plain JSON and the API secret only as a safeStorage
// ciphertext (DPAPI on Windows, Keychain on macOS, libsecret/kwallet on Linux).
// The decrypted secret lives in the main process and the embedded server's env.

const fs = require('node:fs');
const path = require('node:path');
const { app, safeStorage } = require('electron');
const { DEFAULT_API_URL } = require('./connection');

const allowPlaintext = process.env.SHORTLIST_ALLOW_PLAINTEXT_STORAGE === '1';

function file() {
  return path.join(app.getPath('userData'), 'settings.json');
}

function read() {
  try {
    const data = JSON.parse(fs.readFileSync(file(), 'utf8'));
    return {
      apiUrl: typeof data.apiUrl === 'string' ? data.apiUrl : DEFAULT_API_URL,
      encryptedSecret: typeof data.encryptedSecret === 'string' ? data.encryptedSecret : null,
    };
  } catch {
    return { apiUrl: DEFAULT_API_URL, encryptedSecret: null };
  }
}

function write(data) {
  fs.mkdirSync(path.dirname(file()), { recursive: true });
  const temporary = `${file()}.${process.pid}.tmp`;
  fs.writeFileSync(temporary, JSON.stringify(data, null, 2), { mode: 0o600 });
  fs.renameSync(temporary, file());
}

async function status() {
  // Linux without a keyring falls back to a hard-coded key, which is not real
  // protection. Refuse it unless explicitly allowed (headless tests only).
  if (process.platform === 'linux' && safeStorage.getSelectedStorageBackend() === 'basic_text') {
    if (!allowPlaintext) {
      return { available: false, message: 'No system keyring was found, so the secret cannot be stored safely.' };
    }
    safeStorage.setUsePlainTextEncryption(true);
  }
  const available = await safeStorage.isAsyncEncryptionAvailable();
  return available
    ? { available: true, message: '' }
    : { available: false, message: 'Secure storage is not available on this system.' };
}

function settings() {
  const data = read();
  return { apiUrl: data.apiUrl, hasSecret: !!data.encryptedSecret };
}

async function secret() {
  const { encryptedSecret } = read();
  if (!encryptedSecret || !(await status()).available) return null;
  try {
    const { result, shouldReEncrypt } = await safeStorage.decryptStringAsync(
      Buffer.from(encryptedSecret, 'base64'),
    );
    if (shouldReEncrypt) await save({ secret: result });
    return result;
  } catch {
    return null; // e.g. settings copied from another user account
  }
}

/** Save the URL and, when supplied, a new secret. */
async function save({ apiUrl, secret: value }) {
  const data = read();
  if (apiUrl !== undefined) data.apiUrl = apiUrl;
  if (value !== undefined) {
    const state = await status();
    if (!state.available) throw new Error(state.message);
    data.encryptedSecret = (await safeStorage.encryptStringAsync(value)).toString('base64');
  }
  write(data);
}

module.exports = { settings, secret, save, status, file };
