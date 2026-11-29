'use strict';
const path = require('node:path');
const fs = require('node:fs/promises');
const {
  app,
  BrowserWindow,
  Menu,
  dialog,
  ipcMain,
  protocol,
  session,
  shell,
} = require('electron');
const { DEFAULT_API_URL, validateApiUrl, validateSecret, testConnection } = require('./connection');
const store = require('./settings-store');
const { startServer } = require('./server');

if (process.env.SHORTLIST_USER_DATA) app.setPath('userData', path.resolve(process.env.SHORTLIST_USER_DATA));
if (!app.requestSingleInstanceLock()) app.exit(0);

const SERVER_DIR = app.isPackaged
  ? path.join(process.resourcesPath, 'web-server')
  : path.join(__dirname, '..', 'web-server');
const SETTINGS_DIR = path.join(__dirname, 'settings');
const SETTINGS_URL = 'shortlist://settings/settings.html';
const SETTINGS_CSP =
  "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'";
const MIME = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript' };

// The settings page is served from a privileged custom scheme rather than file://.
protocol.registerSchemesAsPrivileged([
  { scheme: 'shortlist', privileges: { standard: true, secure: true } },
]);

let mainWindow = null;
let settingsWindow = null;
let server = null;

const log = (line) => {
  if (!app.isPackaged && line) console.log(`[web] ${line}`);
};

// ---------- embedded server ----------

async function launchServer() {
  const { apiUrl } = store.settings();
  const secret = await store.secret();
  const previousPort = server?.port;
  if (server) await server.stop();
  server = null;
  server = await startServer({ serverDir: SERVER_DIR, apiUrl, secret, port: previousPort, log });
  return server;
}

// ---------- navigation and link safety ----------

function isAppUrl(url) {
  try {
    const target = new URL(url);
    if (target.protocol === 'shortlist:') return target.host === 'settings';
    return !!server && target.origin === new URL(server.url).origin;
  } catch {
    return false;
  }
}

function openExternally(url) {
  try {
    const target = new URL(url);
    if (['http:', 'https:', 'mailto:'].includes(target.protocol) && !isAppUrl(url)) {
      shell.openExternal(target.toString());
    }
  } catch {
    /* ignore malformed links */
  }
}

app.on('web-contents-created', (_event, contents) => {
  // Every new window (job links use target="_blank") goes to the system browser.
  contents.setWindowOpenHandler(({ url }) => {
    openExternally(url);
    return { action: 'deny' };
  });
  const guard = (event, url) => {
    if (!isAppUrl(url)) {
      event.preventDefault();
      openExternally(url);
    }
  };
  contents.on('will-navigate', guard);
  contents.on('will-redirect', guard);
  contents.on('will-attach-webview', (event) => event.preventDefault());
});

// ---------- windows ----------

const secureWebPreferences = {
  contextIsolation: true,
  sandbox: true,
  nodeIntegration: false,
  nodeIntegrationInWorker: false,
  webSecurity: true,
  allowRunningInsecureContent: false,
  webviewTag: false,
};

function createMainWindow() {
  mainWindow = new BrowserWindow({
    width: 1280,
    height: 900,
    minWidth: 900,
    minHeight: 640,
    show: false,
    title: 'Shortlist',
    backgroundColor: '#ffffff',
    // No preload: the Next.js page gets no Electron or Node APIs at all.
    webPreferences: { ...secureWebPreferences },
  });
  mainWindow.once('ready-to-show', () => mainWindow?.show());
  mainWindow.on('closed', () => {
    mainWindow = null;
  });
  return mainWindow;
}

function openSettings({ firstRun = false } = {}) {
  if (settingsWindow) {
    settingsWindow.focus();
    return settingsWindow;
  }
  settingsWindow = new BrowserWindow({
    parent: mainWindow ?? undefined,
    modal: !!mainWindow,
    width: 540,
    height: 600,
    resizable: false,
    minimizable: false,
    maximizable: false,
    show: false,
    title: 'Shortlist settings',
    backgroundColor: '#ffffff',
    webPreferences: { ...secureWebPreferences, preload: path.join(__dirname, 'preload-settings.js') },
  });
  settingsWindow.removeMenu();
  settingsWindow.once('ready-to-show', () => settingsWindow?.show());
  settingsWindow.on('closed', () => {
    settingsWindow = null;
  });
  settingsWindow.loadURL(firstRun ? `${SETTINGS_URL}?firstRun=1` : SETTINGS_URL);
  return settingsWindow;
}

function buildMenu() {
  const isMac = process.platform === 'darwin';
  const template = [
    ...(isMac ? [{ role: 'appMenu' }] : []),
    {
      label: 'File',
      submenu: [
        { label: 'Settings…', accelerator: 'CmdOrCtrl+,', click: () => openSettings() },
        { type: 'separator' },
        isMac ? { role: 'close' } : { role: 'quit' },
      ],
    },
    { role: 'editMenu' },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        ...(app.isPackaged ? [] : [{ role: 'toggleDevTools' }]),
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
    { role: 'windowMenu' },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

// ---------- settings IPC (only the settings page may call these) ----------

function fromSettings(event) {
  return (
    !!settingsWindow &&
    event.sender === settingsWindow.webContents &&
    !!event.senderFrame &&
    event.senderFrame.url.startsWith('shortlist://settings/')
  );
}

function readInput(input) {
  const value = input && typeof input === 'object' ? input : {};
  const apiUrl = typeof value.apiUrl === 'string' ? value.apiUrl.slice(0, 2048) : '';
  const secret = typeof value.secret === 'string' ? value.secret.trim() : '';
  return { apiUrl, secret };
}

function handle(channel, fn) {
  ipcMain.handle(channel, async (event, input) => {
    if (!fromSettings(event)) throw new Error('Not allowed.');
    try {
      return await fn(input);
    } catch (error) {
      return { ok: false, message: error instanceof Error ? error.message : String(error) };
    }
  });
}

handle('settings:get', async () => {
  const current = store.settings();
  const storage = await store.status();
  // Only whether a secret exists is shared, never the secret itself.
  return { ok: true, ...current, defaultApiUrl: DEFAULT_API_URL, storage };
});

handle('settings:test', async (input) => {
  const { apiUrl, secret } = readInput(input);
  const origin = validateApiUrl(apiUrl);
  const value = secret ? validateSecret(secret) : await store.secret();
  return testConnection(origin, value);
});

handle('settings:save', async (input) => {
  const { apiUrl, secret } = readInput(input);
  const origin = validateApiUrl(apiUrl);
  if (secret) validateSecret(secret);
  else if (!store.settings().hasSecret) throw new Error('Enter the API secret.');
  await store.save({ apiUrl: origin, secret: secret || undefined });
  await launchServer();
  if (!mainWindow) createMainWindow();
  await mainWindow.loadURL(server.url);
  settingsWindow?.close();
  return { ok: true, message: 'Saved.' };
});

handle('settings:close', async () => {
  settingsWindow?.close();
  return { ok: true };
});

// ---------- lifecycle ----------

async function serveSettingsPage(request) {
  const { host, pathname } = new URL(request.url);
  const file = path.normalize(path.join(SETTINGS_DIR, decodeURIComponent(pathname)));
  if (host !== 'settings' || !file.startsWith(SETTINGS_DIR + path.sep) || !MIME[path.extname(file)]) {
    return new Response('Not found', { status: 404 });
  }
  try {
    return new Response(await fs.readFile(file), {
      headers: {
        'Content-Type': MIME[path.extname(file)],
        'Content-Security-Policy': SETTINGS_CSP,
        'X-Content-Type-Options': 'nosniff',
      },
    });
  } catch {
    return new Response('Not found', { status: 404 });
  }
}

app.on('second-instance', () => {
  const target = settingsWindow ?? mainWindow;
  if (target) {
    if (target.isMinimized()) target.restore();
    target.focus();
  }
});

app.whenReady().then(async () => {
  protocol.handle('shortlist', serveSettingsPage);
  // The app needs no camera, notifications, geolocation, etc.
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) =>
    callback(permission === 'clipboard-sanitized-write'),
  );
  session.defaultSession.setPermissionCheckHandler(
    (_wc, permission) => permission === 'clipboard-sanitized-write',
  );
  buildMenu();
  try {
    await launchServer();
  } catch (error) {
    dialog.showErrorBox('Shortlist could not start', error instanceof Error ? error.message : String(error));
    app.quit();
    return;
  }
  createMainWindow();
  await mainWindow.loadURL(server.url);
  if (!store.settings().hasSecret || !(await store.secret())) openSettings({ firstRun: true });
});

app.on('activate', async () => {
  if (!mainWindow && server) {
    createMainWindow();
    await mainWindow.loadURL(server.url);
  }
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

let quitting = false;
app.on('before-quit', (event) => {
  if (quitting || !server) return;
  event.preventDefault();
  quitting = true;
  server.stop().finally(() => app.quit());
});
