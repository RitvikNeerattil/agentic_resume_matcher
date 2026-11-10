import json
import os
from pathlib import Path
from .schemas import Posting
from .settings import ROOT


def validate_catalog(value):
    if not isinstance(value, list) or not 5 <= len(value) <= 30:
        raise ValueError('Supply a JSON array of 5 to 30 job postings.')
    jobs = [Posting.model_validate(item).model_dump() for item in value]
    if len({job['job_id'] for job in jobs}) != len(jobs):
        raise ValueError('Each job posting needs a unique job_id.')
    return jobs


def catalog():
    configured = os.getenv('JOB_CATALOG_PATH')
    path = Path(configured) if configured else ROOT / 'api/data/example-jobs.json'
    return validate_catalog(json.loads(path.read_text(encoding='utf-8'))), not bool(configured)
