# Docker and Vercel deployment

The application has four independent responsibilities: Next.js serves the interface and private API proxy, FastAPI validates uploads, Redis stores temporary work/results, and an RQ worker runs the Python matcher. This keeps multi-minute inference outside a browser HTTP request. There is no permanent resume store. Ollama is an optional fifth service for live local review models.

```mermaid
flowchart LR
    U[Browser: upload and poll] --> W[Next.js + shadcn/ui]
    W -->|service secret + session| A[FastAPI]
    A --> R[(Private Redis queue and results)]
    R <--> B[RQ worker]
    B --> P[Existing matching pipelines]
    P --> N[Frozen neural reranker]
    P --> L[Ollama / configured model provider]
```

## Local Docker

Install Docker Desktop or Docker Engine with Compose, then run from the repository root:

```sh
python3 scripts/setup_app.py
docker compose up --build
```

Open `http://localhost:3000`, select **Use a sample resume**, then **Find my matches**. The setup script appends missing application settings and preserves existing `.env` credentials. If settings already contain placeholders, replace them with valid values. The default demo is functional without model downloads and is clearly labeled text overlap over fictional jobs.

`docker compose down` stops the app. The model cache and optional Ollama model volume remain for reuse. Redis is private and in memory, with persistence disabled. Do not use `down -v` unless you intend to delete the cached model downloads too. Use `WEB_PORT=3100 docker compose up --build` to select another loopback port.

Images run as nonroot users for the frontend, API and worker. The frontend image uses Next.js [standalone output](https://nextjs.org/docs/app/api-reference/config/next-config-js/output). `.dockerignore` excludes resumes, research data, results, local credentials, Git metadata and dependency directories from the relevant build contexts. npm has a committed lockfile; Python direct dependencies and inference library versions are pinned.

## Enable the real models

Edit `.env`:

```dotenv
MATCH_MODE=live
WORKER_TARGET=inference
OLLAMA_BASE_URL=http://ollama:11434
```

Start Ollama and install the reviewer model before submitting a live comparison:

```sh
docker compose --profile models up -d ollama
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
docker compose --profile models up --build -d
```

The live worker installs CPU PyTorch and Transformers and downloads the pinned Qwen3-Reranker-0.6B weights on first use. Cache downloads need disk space and network access. CPU inference can be slow; use a small collection first and provision model hardware according to measured latency. The worker enforces a 30-minute scan timeout. For an already running host Ollama on Docker Desktop, use `OLLAMA_BASE_URL=http://host.docker.internal:11434` and omit the `models` profile. For a GPU host, supply the protected model-service URL and a GPU-capable image/configuration as appropriate; this CPU image does not add GPU support.

The default config is the experimental evidence-rerank 4B profile. Selecting **Specialist review team** invokes `orchestrator.match`; **Single reviewer** invokes `single_agent.match`. Both get the same uploaded sources and job pool. Set `MATCH_CONFIG` in the worker to a different trusted config to evaluate another model; changing models is not an accuracy claim. The research README retains the measured results and unmet 0.80 target. The web interface displays relative rank and evidence, not an invented fit percentage.

Provide real jobs through the UI's JSON upload, or bind-mount an operator catalog into the API and set `JOB_CATALOG_PATH`. See the [catalog schema](../api/README.md#catalog-format). No paid job-search provider or research-pool reuse is hidden behind the example collection.

## Vercel

Import the repository into Vercel and configure the frontend project as follows. The project root is **`web`**, rather than the repository root that contains the Python API.

| Setting | Value |
|---|---|
| Root Directory | `web` |
| Framework Preset | Next.js |
| Node.js | `24.x` (pinned by `package.json` and `.nvmrc`) |
| Install Command | `npm ci` |
| Build Command | `npm run build` |
| Output Directory | Framework default; do not set `out` or `standalone` |
| Include source files outside Root Directory | Off; Python and model files are not frontend dependencies |
| Function region | `iad1`, aligned with the backend template; move both near your Redis if needed |

Set the following **in each applicable Production and Preview environment**, then redeploy. Vercel supplies these values at build and runtime; `.env.local` is only for local development. See [Vercel monorepos](https://vercel.com/docs/monorepos), [Node version overrides](https://vercel.com/docs/functions/runtimes/node-js/node-js-versions), and [environment variables](https://vercel.com/docs/environment-variables).

| Frontend variable | Value |
|---|---|
| `MATCH_API_URL` | Deployed HTTPS API **origin**, such as `https://matcher.example.com`; no `/api` path, credentials or query |
| `API_SECRET` | Same random secret of at least 32 characters as the Python API |
| `MATCH_API_BYPASS_SECRET` | Optional: the **backend project's** Protection Bypass for Automation secret |

These variables stay server-only. The build fails early on Vercel for missing/placeholder settings or an HTTP/local API origin. An unconfigured local build can still render the UI. If the backend uses Vercel deployment protection, set its automation secret as `MATCH_API_BYPASS_SECRET`; the proxy sends it in a header only to the configured API and never to the browser. See [Vercel's protection header](https://vercel.com/docs/deployment-protection/methods-to-bypass-deployment-protection/protection-bypass-automation). An HTML login gate produces an actionable JSON error instead of breaking the upload UI.

The native Next.js build keeps the page static for CDN delivery and runs only the API proxy as short Node functions. All frontend API routes have a 30-second cap and a 25-second upstream timeout. `BUILD_STANDALONE` is set only by the frontend Docker builder, which retains its standalone image. Do not set it in Vercel. The committed lockfile and cached npm install support repeatable builds; `.vercelignore` files exclude local credentials, model caches, research data, dependency folders and browser artifacts from CLI uploads.

Long reviews poll at 3 seconds initially, 8 seconds after 30 seconds, and 15 seconds after two minutes. Consecutive network failures back off to at most 30 seconds. Hidden tabs pause polling, visible tabs reconnect immediately, and unmounted requests are aborted. This reduces Vercel invocations while preserving the background job. Warm API instances reuse bounded Redis pools, and Redis I/O for enqueueing runs outside the async event loop.

The API/worker can run on a container host with private Redis and your model service. Vercel also currently supports container HTTP functions and continuous worker daemons in beta; a Compose file is not itself a Vercel deployment manifest. See the current [Vercel Docker guide](https://vercel.com/kb/guide/docker).

For a Vercel-hosted backend, this repository supplies an **optional deployment template**, `deploy/vercel-backend.json`, with a container API service and one 4 GiB worker daemon in `iad1`. It is prepared for the documented platform configuration but has not been deployed or validated against a Vercel account:

1. Create a separate backend Vercel project with the repository root as its Root Directory. Copy the supplied template to that project's root `vercel.json` so its source paths resolve from the repository root. Keep the frontend project rooted at `web`.
2. Set `API_SECRET`, `PORT=8000`, a **TCP-compatible** managed `REDIS_URL` using TLS (`rediss://`), `MATCH_MODE=live`, `MATCH_CONFIG=/app/shared/reranker_4b_experiment.json`, and a protected reachable `OLLAMA_BASE_URL`. Leave `RERANKER_CACHE_DIR` at the image default `/opt/model_cache`. A REST-only Redis endpoint will not work with RQ. Use a separate Redis database/instance for each environment.
3. The configured **4 GiB daemon requires Pro or Enterprise** under the current [daemon limits](https://vercel.com/docs/daemons/limits); Hobby supports only 1–2 GiB instances. Confirm beta availability and quotas before deploying this template. Its CPU/memory allocation is a starting point to load-test, not a guarantee for all resume lengths. Keep API, Redis and worker close geographically. The pinned reranker assets are baked into a cached image layer, so replacement workers load them offline despite ephemeral disk. The reviewer model service still needs its own suitable compute.
4. Test in production with synthetic documents first. Daemons currently run only in production, so a preview API may enqueue work with no preview worker. Keep previews in demo mode backed by an independent running demo worker, or use a separately hosted worker for previews. Check [daemon behavior and limits](https://vercel.com/docs/daemons).
5. Point the frontend at the backend URL and configure access controls so server-to-server requests can reach it. The API's service secret remains required. If platform deployment protection adds another gate, configure a server-side bypass or restrict the API through your chosen network/gateway policy.

The template uses the shared `api/Dockerfile#base` HTTP stage and `api/Dockerfile#vercel-worker` daemon stage. The API contains no PyTorch or model weights. Worker dependencies and pinned assets have their own Docker cache layers; changing application code does not reinstall PyTorch or download the reranker. The Vercel worker defaults to `HF_HUB_OFFLINE=1`, so changing the reranker model or revision requires rebuilding its cached-model stage with the corresponding config. Local Compose's `inference` stage continues to use its writable model-cache volume. The daemon has a long termination grace period so RQ can finish an in-progress scan during rollout. Redis must remain private or authenticated with TLS. For a shared live app, enable deployment access control and edge rate limiting; anonymous session cookies isolate results but are not user accounts.

The frontend caps resume uploads at 3 MB and total requests at 4 MB to leave headroom under Vercel's documented [4.5 MB function payload limit](https://vercel.com/docs/errors/function_payload_too_large). Next.js only proxies short enqueue/poll requests; inference never runs inside a Next.js request. The proxy rejects cross-origin mutations, keeps private responses uncached, and does not expose model keys to the browser. Preserve the original `Host` header if placing a reverse proxy in front of the standalone frontend.

## Verify before deployment

```sh
# Existing research regression tests (no inference)
python3 -m unittest discover -s shared -p 'test_*.py'
# API integration checks
.venv-web/bin/python -m unittest discover -s api/tests -v
# Frontend, against a running default demo stack
cd web
npm ci
npm test
npm run typecheck
npm run build
npx playwright install chromium
npm run test:e2e
```

The GitHub workflow in `.github/workflows/web.yml` runs the frontend checks on Node 24 using synthetic build settings; it never deploys. `npm test` covers production configuration validation, private proxy behavior, deployment protection, payload limits and polling backoff. The API and browser checks cover the full local demo flow. No command here publishes the project automatically. These checks validate application integration, not live ranking quality or an nDCG improvement.
