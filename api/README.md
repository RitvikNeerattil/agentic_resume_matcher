# Matching API and worker

FastAPI adapts the existing Python matching code to the web app. Redis and RQ keep inference outside HTTP request lifetimes. The API accepts a resume, extracts text, validates the collection, queues a scan and returns `202` with its ID. A separate worker invokes `orchestrator.match` or `single_agent.match`; the browser polls through Next.js until results are ready.

| Component | Responsibility |
|---|---|
| `main.py` | Upload limits, service/session authentication, enqueue, polling and deletion |
| `documents.py` | In-memory PDF, DOCX and TXT extraction; actionable errors for scanned/encrypted files |
| `schemas.py`, `catalog.py` | Validated preferences and a job collection independent of research data |
| `matching.py` | Demo text overlap or the existing live pipelines; safe product result projection |
| `tasks.py`, `worker.py` | Queue execution, stage updates, cleanup and bounded result retention |

## Configuration

| Variable | Used by | Default / purpose |
|---|---|---|
| `API_SECRET` | Next.js, API | Required random secret of at least 32 characters, shared only server to server |
| `MATCH_API_URL` | Next.js | API origin; `http://api:8000` in Compose |
| `MATCH_API_BYPASS_SECRET` | Next.js | Optional backend Vercel automation bypass secret; forwarded only server to server |
| `REDIS_URL` | API, worker | `redis://localhost:6379/0`; supports `rediss://` for managed TLS Redis |
| `MATCH_MODE` | API | `demo` or `live`; persisted per request |
| `MATCH_CONFIG` | Worker | `shared/reranker_4b_experiment.json`; trusted operator configuration only |
| `OLLAMA_BASE_URL` | Worker | Optional override for the configured Ollama server |
| `RERANKER_CACHE_DIR` | Worker | Optional model-cache directory; Compose mounts a named volume |
| `JOB_CATALOG_PATH` | API | Optional JSON path; otherwise the fictional example collection |

Compose also uses `WORKER_TARGET=base` for demo or `inference` for model dependencies, and `WEB_PORT=3000` for its loopback web port. Configuring a remote API model requires a matching model configuration and its server-side credentials in the worker; no browser input can change model endpoints or paths. The default live configuration uses local Ollama and the pinned frozen neural reranker. No accuracy guarantee is implied.

The optional Vercel template selects the shared Dockerfile's `base` and `vercel-worker` targets. Only the latter contains model libraries and the pinned reranker assets, cached in the image at `/opt/model_cache` for offline startup. Warm API instances reuse Redis connection pools with short network timeouts. The worker retains blocking Redis waits appropriate for RQ. Enqueueing and extraction run in the API thread pool so they do not block concurrent status requests.

## Catalog format

Supply a JSON array of 5–30 jobs. IDs must be unique; titles and descriptions are required. Descriptions must contain 60–20,000 characters. A custom upload may be at most 512 KB. Optional metadata supports comparison and links; unknown fields are rejected, including research labels and scores.

```json
[
  {
    "job_id": "backend-001",
    "title": "Backend Engineer",
    "company": "Your company",
    "location": "New York, NY",
    "work_type": "Hybrid",
    "salary": "$100k–$140k",
    "description": "Build Python APIs with PostgreSQL and Redis. Collaborate with the product team, write tests, and maintain reliable production services.",
    "url": "https://example.com/careers/backend-001"
  }
]
```

The example above illustrates one record; a usable collection needs at least five. `work_type` accepts `Remote`, `Hybrid`, `On-site` or `Not specified`. URLs accept only HTTP(S); the service does not fetch them. Missing salary/location information is shown as unavailable. Preferences guide live reviews and are not hard filters. Demo mode ignores preferences and pipeline choice.

For a shared custom catalog, set `JOB_CATALOG_PATH` to an absolute path in the API container and bind-mount the JSON read-only. A bad configured catalog fails API startup. Each queue payload snapshots the selected postings, so later catalog changes do not change an in-flight result. No database, accounts or external job-board integration is required for this version.

## HTTP contract

All endpoints except `/health` require `Authorization: Bearer <API_SECRET>` and an alphanumeric `X-Session-Token` of 32–128 characters. Next.js creates that random token in an HttpOnly cookie and forwards it privately. Each result belongs to the hash of the submitting session; another session gets `404`. Do not expose these headers or the Redis endpoint to the browser.

| Endpoint | Behavior |
|---|---|
| `GET /health` | Redis connectivity check |
| `GET /catalog` | Collection, demo/live flag and example designation |
| `POST /matches` | Multipart `resume`, JSON-string `preferences`, optional `jobs_file`; returns ID with `202` |
| `GET /matches/{id}` | `queued`, `running`, `completed` with results, or `failed` with a safe error |
| `DELETE /matches/{id}` | Delete queued/completed/failed scan and payload; active scans return `409` |

There is a one-minute start limit per session and a 20-waiting-job queue cap. These bound normal use, but anonymous cookies are not account authentication or a comprehensive abuse defense. Protect a shared live deployment with deployment access control and an edge rate limit. The queue is serialized as JSON, never pickle. A worker processes one scan at a time; the matching pipeline retains its bounded parallel reviewers. Jobs expire if not started within ten minutes and have a 30-minute execution timeout. Additional workers increase resource usage; scale them only with the model service capacity.

## Data lifetime

The entire request is capped at 4 MB, with resumes capped at 3 MB/12 PDF pages/30,000 extracted characters. Multipart files remain in memory within that bound and are closed after parsing. No original upload or full resume is written to application files, job descriptions, or access logs. Pending extracted text expires within an hour and is deleted after worker completion, including handled failure. Results include relevant resume quotes; RQ expires them one hour after completion. Result deletion also removes queued payloads. A hard worker termination still leaves the independent payload TTL in force.

Compose disables Redis disk persistence and publishes no Redis/API ports by default. An API or worker restart preserves pending Redis state; a Redis restart clears it. A hosted Redis operator must configure backups, persistence, access control and retention to match the intended privacy policy. Live mode sends the supplied text to the operator's configured model provider. This app does not call model providers in demo mode.

## Tests

```sh
python3.11 -m venv .venv-web
.venv-web/bin/pip install -r api/requirements-dev.txt
.venv-web/bin/python -m unittest discover -s api/tests -v
```

Tests use fake Redis with real RQ JSON serialization, actual document parsers, session ownership, deletion, rate limiting, safe failures, custom catalogs and routing to both existing pipelines. Live model execution is stubbed in the adapter test; the separate research tests cover matching behavior. See [deployment](../deploy/README.md) to run the actual worker and model service.
