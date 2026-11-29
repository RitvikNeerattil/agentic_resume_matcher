# Shortlist desktop

An Electron wrapper around the Next.js app in [`../web`](../web). The web build stays the same for Vercel. The desktop app builds it with `BUILD_STANDALONE=1` and runs that server inside Electron on `127.0.0.1` with a random port, so the `/api/*` routes and `proxy()` in `web/src/lib/backend.ts` work unchanged.

![Shortlist desktop results](docs/screenshots/app-results.png)

## Run it in development

Start the API stack with its port published on `127.0.0.1:8000`, from the repository root:

```sh
python3 scripts/setup_app.py
docker compose -f compose.yaml -f compose.dev.yaml up --build -d redis api worker
```

Then, in `desktop/`:

```sh
npm ci
npm run dev
```

`npm run dev` builds `web/` as a standalone server (running `npm ci` there first if needed), copies it to `desktop/web-server/` and opens the app. `npm start` reopens it without rebuilding.

On first launch a settings window asks for the **API URL** (default `http://127.0.0.1:8000`) and the **API secret**, which is the `API_SECRET` value in the root `.env`. **Test connection** checks `/health` and then an authenticated `/catalog` request. Change these later in **File > Settings** (`Ctrl+,`).

## Security

- The secret is encrypted with Electron `safeStorage` (DPAPI on Windows) and stored in the app's user-data `settings.json`. It is decrypted in the main process and passed only in the embedded server's environment. No renderer ever receives it, and the settings page only learns whether one is saved.
- The main window has no preload. Both windows use `contextIsolation`, `sandbox` and no `nodeIntegration`. The settings page runs from a custom `shortlist://` scheme with a strict CSP, and its IPC handlers reject other senders.
- New windows and off-site navigation are blocked and opened in the system browser instead (only `http`, `https` and `mailto`). Web permission requests are denied except clipboard writes.
- The embedded server gets a minimal environment and listens on loopback only. `.env` files are stripped from the bundled server so local credentials never end up in the installer.
- Packaged builds flip Electron fuses: no `ELECTRON_RUN_AS_NODE`, no `NODE_OPTIONS`, no inspect flags, app code only from `app.asar`, cookie encryption on.

## Windows installer

On Windows:

```sh
npm run dist
```

This writes an NSIS installer to `desktop/dist/Shortlist-Setup-<version>.exe`. Build it on Windows, since electron-builder needs Wine to make Windows installers on other systems. `npm run pack` makes an unpacked app for the current platform.

## Tests

```sh
npm test                                         # settings validation and connection check
SHORTLIST_TEST_API_SECRET=<API_SECRET> npm run test:e2e   # PowerShell: $env:SHORTLIST_TEST_API_SECRET="..."; npm run test:e2e
```

The end-to-end test launches Electron against the running demo API. It saves settings through the UI, runs a full match with `web/public/sample-resume.txt`, checks that the secret is encrypted on disk and absent from the page, and checks that `window.open` and off-site navigation go to the system browser.
