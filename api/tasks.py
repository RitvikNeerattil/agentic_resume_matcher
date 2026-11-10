import json
from rq import get_current_job
from .settings import connection, RETENTION
from .matching import demo_match, live_match


def run_match(scan_id):
    redis = connection()
    job = get_current_job()

    def stage(message):
        if job:
            job.meta['stage'] = message
            job.save_meta()

    key = f'payload:{scan_id}'
    raw = redis.get(key)
    if raw is None:
        return {'error': 'This request expired. Upload your resume again.'}
    payload = json.loads(raw)
    try:
        stage('Comparing your resume with the selected jobs')
        matcher = demo_match if payload['mode'] == 'demo' else live_match
        kwargs = {} if payload['mode'] == 'demo' else {'stage': stage}
        matches = matcher(payload['resume'], payload['preferences'], payload['jobs'], **kwargs)
        return {'matches': matches, 'mode': payload['mode'], 'example_catalog': payload['example_catalog'],
                'pipeline': payload['preferences']['pipeline'], 'job_count': len(payload['jobs'])}
    except Exception as exc:
        # No exception repr, model response, file contents or resume in public results/logs.
        print(f'Match failed ({type(exc).__name__})', flush=True)
        return {'error': 'Matching could not finish. Check the model service and configuration, then try again.'}
    finally:
        redis.delete(key)
        # Ownership/result expire independently after completion.
        redis.expire(f'owner:{scan_id}', RETENTION)
