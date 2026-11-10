# Shortlist frontend

A responsive Next.js App Router application using TypeScript, Tailwind CSS and shadcn/ui components from the official `new-york` registry. The source components live in `src/components/ui/`; `components.json` supports adding more with the shadcn CLI.

Users upload a PDF, DOCX or UTF-8 TXT resume, optionally add preferences, and compare against either the configured job catalog or their own JSON collection. Results include five ranked roles, source-grounded findings in live mode, expandable job descriptions, comparison of up to three roles, JSON export, and deletion. The browser reconnects to pending comparisons after a refresh in the same tab. A keyboard-accessible upload button also supports drag and drop.

## Run

From the repository root:

```sh
python3 scripts/setup_app.py
docker compose up --build
```

Open `http://localhost:3000`. The default is **demo mode**: deterministic text overlap and fictional example jobs. It needs no model download or API key. Both pipeline choices use the same demo ranking. Live inference is opt-in; follow [deployment and live-mode setup](../deploy/README.md).

For frontend development with hot reload:

```sh
# From the repository root
docker compose -f compose.yaml -f compose.dev.yaml up --build -d redis api worker
cd web
npm ci
npm run dev
```

`scripts/setup_app.py` creates `web/.env.local` with server-only `MATCH_API_URL` and `API_SECRET`, preserving any existing values. Never prefix either setting with `NEXT_PUBLIC_`. Only the Next.js route handlers contact Python; browsers receive an HttpOnly, SameSite session cookie. The API secret does not enter the client bundle.

For Vercel, choose **Root Directory `web`**, keep the framework's default output directory, and set an HTTPS `MATCH_API_URL` plus `API_SECRET` in both Production and Preview. Node 24 and `iad1` are pinned. A protected backend can use the optional server-only `MATCH_API_BYPASS_SECRET`. Vercel builds reject invalid deployment settings early. Docker alone sets `BUILD_STANDALONE=1`; Vercel uses native Next.js output. See the [complete deployment settings](../deploy/README.md#vercel).

## Job collection

The app does not scrape job boards. The built-in 12 roles and sample resume are fictional. Use the template download in **Your own jobs** to supply 5–30 real postings, or configure an operator-managed catalog. The research dataset and held-out evaluation pools are never used by this app. See the [API catalog format](../api/README.md).

## Checks

```sh
npm test
npm run typecheck
npm run build
npx playwright install chromium
# Against a running Docker demo stack:
npm run test:e2e
# Or: PLAYWRIGHT_BASE_URL=http://127.0.0.1:3100 npm run test:e2e
```

Playwright covers desktop and mobile uploads, ranked results, findings, role details, side-by-side comparison, refresh/reconnect, deletion, sample/template flows, invalid files, and API downtime. It checks horizontal overflow and captures screenshots. Browser tests use the real API, Redis and worker; they require demo mode and the default example catalog. They do not establish live model accuracy.

Unit checks cover Vercel configuration, HTTPS/session handling, protected backend headers, upload limits and polling backoff. Polling slows during long reviews and pauses in hidden tabs to reduce function invocations. The GitHub workflow runs unit checks, typechecking and a native Vercel-style build on Node 24.

The [Vercel guide](../deploy/README.md#vercel) describes the frontend project, a container API and optional Vercel worker daemon. Nothing is published by local setup or tests.
