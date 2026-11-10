"""Authenticated server-to-server API. Browser access goes through Next.js."""
import hashlib
import hmac
import json
import os
import secrets
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError
from redis.exceptions import RedisError
from rq.job import Job
from rq.exceptions import NoSuchJobError
from rq.serializers import JSONSerializer
from starlette.formparsers import MultiPartParser
from . import settings
from .catalog import catalog, validate_catalog
from .documents import extract_resume
from .schemas import Preferences

# Starlette otherwise spills files above 1 MB to its temporary directory.
# The ASGI limit below bounds the entire request before this threshold is reached.
MultiPartParser.spool_max_size = settings.MAX_BODY


@asynccontextmanager
async def lifespan(app):
    if len(os.getenv('API_SECRET', '')) < 32:
        raise RuntimeError('Set API_SECRET to a random secret of at least 32 characters.')
    settings.mode()
    catalog()  # Fail early for a malformed configured catalog.
    yield


app = FastAPI(title='Shortlist API', docs_url=None, redoc_url=None, lifespan=lifespan)


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        size = 0

        async def limited():
            nonlocal size
            message = await receive()
            size += len(message.get('body', b''))
            if size > settings.MAX_BODY:
                raise HTTPException(413, 'The total upload must be smaller than 4 MB.')
            return message
        await self.app(scope, limited, send)


app.add_middleware(BodyLimit)


def authorize(authorization: str = Header(default=''), x_session_token: str = Header(default='')):
    secret = os.getenv('API_SECRET', '')
    if len(secret) < 32 or not hmac.compare_digest(authorization, 'Bearer ' + secret):
        raise HTTPException(401, 'Unauthorized')
    if not 32 <= len(x_session_token) <= 128 or not x_session_token.isalnum():
        raise HTTPException(401, 'Missing session')
    return hashlib.sha256(x_session_token.encode()).hexdigest()


def db():
    return settings.connection(socket_timeout=5)


@app.exception_handler(RedisError)
async def redis_error(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse({'detail': 'The matching service is temporarily unavailable.'}, status_code=503)


@app.get('/health')
def health(redis=Depends(db)):
    redis.ping()
    return {'status': 'ok'}


@app.get('/catalog')
def get_catalog(session=Depends(authorize)):
    jobs, example = catalog()
    return {'count': len(jobs), 'example': example, 'mode': settings.mode(),
            'jobs': jobs, 'retention_minutes': settings.RETENTION // 60}


@app.post('/matches', status_code=202)
async def create_match(resume: UploadFile = File(...), preferences: str = Form('{}'),
                       jobs_file: UploadFile = File(default=None),
                       session=Depends(authorize), redis=Depends(db)):
    try:
        prefs = Preferences.model_validate_json(preferences).model_dump()
        content = await resume.read(settings.MAX_UPLOAD + 1)
        text = await run_in_threadpool(extract_resume, resume.filename or '', content)
        jobs, example = catalog()
        if jobs_file:
            raw_jobs = await jobs_file.read(512 * 1024 + 1)
            if len(raw_jobs) > 512 * 1024:
                raise ValueError('The jobs JSON file must be smaller than 512 KB.')
            jobs = validate_catalog(json.loads(raw_jobs))
            example = False
    except ValidationError:
        # Pydantic errors can echo supplied text; never relay them verbatim.
        raise HTTPException(422, 'Check the preferences and job fields. Use 5–30 postings with unique job_id, title and a description of 60–20,000 characters.') from None
    except json.JSONDecodeError:
        raise HTTPException(422, 'The job collection is not valid JSON. Download the template and try again.') from None
    except UnicodeDecodeError:
        raise HTTPException(422, 'Use a UTF-8 JSON job collection.') from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    finally:
        await resume.close()
        if jobs_file:
            await jobs_file.close()
    payload = {'resume': text, 'preferences': prefs, 'jobs': jobs,
               'example_catalog': example, 'mode': settings.mode()}
    return await run_in_threadpool(enqueue_match, payload, session, redis)


def enqueue_match(payload, session, redis):
    # Redis network calls belong in the API thread pool, not its async event loop.
    q = settings.queue(redis)
    if q.count >= 20:
        raise HTTPException(429, 'The queue is full. Please try again later.')
    if not redis.set(f'rate:{session}', '1', nx=True, ex=60):
        raise HTTPException(429, 'Please wait one minute before starting another comparison.')
    scan_id = secrets.token_hex(24)
    with redis.pipeline() as transaction:
        transaction.set(f'payload:{scan_id}', json.dumps(payload), ex=settings.RETENTION)
        transaction.set(f'owner:{scan_id}', session, ex=settings.RETENTION * 2)
        transaction.execute()
    try:
        q.enqueue('api.tasks.run_match', scan_id, job_id=scan_id, description='Private resume comparison',
                  job_timeout=1800, ttl=600, result_ttl=settings.RETENTION,
                  failure_ttl=settings.RETENTION, meta={'stage': 'Waiting for an available reviewer'})
    except Exception:
        redis.delete(f'payload:{scan_id}', f'owner:{scan_id}')
        raise
    return {'id': scan_id, 'status': 'queued', 'resume_characters': len(payload['resume'])}


def owned_job(scan_id, session, redis):
    if len(scan_id) != 48 or any(c not in '0123456789abcdef' for c in scan_id):
        raise HTTPException(404, 'Comparison not found or expired.')
    owner = redis.get(f'owner:{scan_id}')
    if owner is None or not hmac.compare_digest(owner.decode(), session):
        raise HTTPException(404, 'Comparison not found or expired.')
    try:
        return Job.fetch(scan_id, connection=redis, serializer=JSONSerializer)
    except NoSuchJobError:
        raise HTTPException(404, 'Comparison not found or expired.') from None


@app.get('/matches/{scan_id}')
def get_match(scan_id: str, session=Depends(authorize), redis=Depends(db)):
    job = owned_job(scan_id, session, redis)
    state = job.get_status(refresh=True)
    if state == 'finished':
        result = job.return_value()
        return {'id': scan_id, 'status': 'failed' if not result or 'error' in result else 'completed',
                **(result or {'error': 'The result expired. Start another comparison.'})}
    if state in ('failed', 'stopped', 'canceled'):
        return {'id': scan_id, 'status': 'failed', 'error': 'Matching stopped before it could finish. Try again.'}
    return {'id': scan_id, 'status': 'running' if state == 'started' else 'queued',
            'stage': job.meta.get('stage', 'Waiting for an available reviewer')}


@app.delete('/matches/{scan_id}', status_code=204)
def delete_match(scan_id: str, session=Depends(authorize), redis=Depends(db)):
    job = owned_job(scan_id, session, redis)
    if job.get_status(refresh=True) == 'started':
        raise HTTPException(409, 'Wait for this comparison to finish before deleting it.')
    job.delete()
    redis.delete(f'payload:{scan_id}', f'owner:{scan_id}')
