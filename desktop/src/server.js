'use strict';
// Runs the Next.js standalone server (built from web/ with BUILD_STANDALONE=1)
// in an Electron utility process bound to 127.0.0.1.

const fs = require('node:fs');
const net = require('node:net');
const path = require('node:path');
const { utilityProcess } = require('electron');

function freePort() {
  return new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.unref();
    probe.on('error', reject);
    probe.listen(0, '127.0.0.1', () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
}

function portIsFree(port) {
  return new Promise((resolve) => {
    const probe = net.createServer();
    probe.unref();
    probe.once('error', () => resolve(false));
    probe.listen(port, '127.0.0.1', () => probe.close(() => resolve(true)));
  });
}

async function waitUntilReady(url, child, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let exited = null;
  child.once('exit', (code) => {
    exited = code;
  });
  while (Date.now() < deadline) {
    if (exited !== null) throw new Error(`The embedded web server exited with code ${exited}.`);
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(2000) });
      await response.body?.cancel();
      if (response.status < 500) return;
    } catch {
      /* not listening yet */
    }
    await new Promise((resolve) => setTimeout(resolve, 150));
  }
  throw new Error('The embedded web server did not start within 30 seconds.');
}

/**
 * @param {{serverDir: string, apiUrl: string, secret: string | null, port?: number, log?: (line: string) => void}} options
 */
async function startServer({ serverDir, apiUrl, secret, port, log = () => {} }) {
  const entry = path.join(serverDir, 'server.js');
  if (!fs.existsSync(entry)) {
    throw new Error(`Missing ${entry}. Run "npm run build:web" in desktop/ first.`);
  }
  const chosen = port && (await portIsFree(port)) ? port : await freePort();
  // Build a minimal environment instead of inheriting the main process's. The
  // secret only ever exists here and in main-process memory.
  const env = {
    NODE_ENV: 'production',
    NEXT_TELEMETRY_DISABLED: '1',
    HOSTNAME: '127.0.0.1',
    PORT: String(chosen),
    MATCH_API_URL: apiUrl,
    API_SECRET: secret || '',
  };
  for (const name of ['SystemRoot', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'TMPDIR', 'LANG', 'TZ', 'LD_LIBRARY_PATH']) {
    if (process.env[name]) env[name] = process.env[name];
  }
  const child = utilityProcess.fork(entry, [], {
    cwd: serverDir,
    env,
    stdio: 'pipe',
    serviceName: 'Shortlist web server',
  });
  child.stdout?.on('data', (chunk) => log(String(chunk).trimEnd()));
  child.stderr?.on('data', (chunk) => log(String(chunk).trimEnd()));
  const url = `http://127.0.0.1:${chosen}`;
  try {
    await waitUntilReady(url, child, 30_000);
  } catch (error) {
    child.kill();
    throw error;
  }
  return {
    url,
    port: chosen,
    stop() {
      return new Promise((resolve) => {
        if (child.pid === undefined) return resolve();
        const timer = setTimeout(resolve, 3000);
        child.once('exit', () => {
          clearTimeout(timer);
          resolve();
        });
        child.kill();
      });
    },
  };
}

module.exports = { startServer };
