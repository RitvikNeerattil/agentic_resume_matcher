"""Presorting, parallel evidence extraction, and evidence-grounded ranking votes."""
from pathlib import Path

from shared.common import clean, prepare_input
from shared.presort import presort_jobs
from .consensus import parallel, rank_consensus
from .validation import validate

PROMPTS = Path(__file__).resolve().parent / 'prompts'


def number_resume(resume):
    """Assign line IDs so the parser selects evidence instead of retyping it."""
    lines = [line.strip() for line in clean(resume).splitlines() if line.strip()]
    return [{'line_id': f'L{i:03}', 'text': line} for i, line in enumerate(lines, 1)]


def resume_schema(lines, provider='ollama'):
    """Constrain local output to the resume's line IDs; hosted output uses a pattern."""
    item = ({'type': 'string', 'enum': [line['line_id'] for line in lines]} if provider == 'ollama'
            else {'type': 'string', 'pattern': '^L[0-9]{3,}$'})
    skill = {'type': 'object', 'properties': {'name': {'type': 'string', 'minLength': 1}, 'evidence_id': item},
             'required': ['name', 'evidence_id'], 'additionalProperties': False}
    return {'type': 'object',
            'properties': {'skills': {'type': 'array', 'items': skill, 'maxItems': 15},
                           'education': {'type': 'array', 'items': item, 'maxItems': 6},
                           'experience': {'type': 'array', 'items': item, 'maxItems': 10}},
            'required': ['skills', 'education', 'experience'], 'additionalProperties': False}


def decode_resume(value, data, resume):
    """Resolve selected line IDs to exact resume lines before checking evidence."""
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    sources = {line['line_id']: line['text'] for line in data['resume_lines']}
    def quote(line_id):
        if not isinstance(line_id, str) or line_id not in sources:
            raise ValueError('Unknown line ID; use only IDs listed in resume_lines')
        return sources[line_id]
    for key in ('skills', 'education', 'experience'):
        if not isinstance(value.get(key), list):
            raise ValueError('Missing resume field: ' + key)
        if len(value[key]) > {'skills': 15, 'education': 6, 'experience': 10}[key]:
            raise ValueError('Too many entries in resume field: ' + key)
    if any(not isinstance(skill, dict) for skill in value['skills']):
        raise ValueError('Invalid skill')
    decoded = {'skills': [{'name': skill.get('name'), 'evidence': quote(skill.get('evidence_id'))}
                          for skill in value['skills']],
               'education': list(dict.fromkeys(quote(i) for i in value['education'])),
               'experience': list(dict.fromkeys(quote(i) for i in value['experience']))}
    return validate('resume', decoded, {'resume': resume})


def parse_resume(client, resume):
    resume = clean(resume)
    lines = number_resume(resume)
    return client.call('resume', {'resume_lines': lines},
                       prompt=(PROMPTS / 'resume.txt').read_text(encoding='utf-8'),
                       schema=resume_schema(lines, client.worker_config('resume').get('provider', 'openai')),
                       validator=lambda value, data: decode_resume(value, data, resume))


def number_jobs(jobs):
    """Keep every description word and metadata field, assigning local line IDs."""
    numbered = []
    for job in jobs:
        lines = [line.strip() for line in clean(job['description']).splitlines() if line.strip()]
        numbered.append({**{k: v for k, v in job.items() if k != 'description'},
                         'description_lines': [{'evidence_id': f'E{i:03}', 'text': line}
                                               for i, line in enumerate(lines, 1)]})
    return numbered


def requirements_schema(numbered_jobs, provider='ollama'):
    """Require every job key and constrain selections to that job's source IDs."""
    fields = ('required', 'preferred', 'constraints')
    properties = {}
    for job in numbered_jobs:
        evidence_ids = [line['evidence_id'] for line in job['description_lines']]
        # OpenAI limits schemas to 1,000 enum values; membership is still
        # checked against this job's source lines by decode_requirements.
        item = ({'type': 'string', 'enum': evidence_ids} if provider == 'ollama'
                else {'type': 'string', 'pattern': '^E[0-9]{3,}$'})
        selection = {'type': 'array', 'items': item, 'maxItems': 4}
        properties[job['job_id']] = {
            'type': 'object',
            'properties': {field: selection for field in fields},
            'required': list(fields),
            'additionalProperties': False,
        }
    return {
        'type': 'object',
        'properties': {
            'jobs': {
                'type': 'object',
                'properties': properties,
                'required': list(properties),
                'additionalProperties': False,
            },
        },
        'required': ['jobs'],
        'additionalProperties': False,
    }


def decode_requirements(value, data, original_jobs):
    """Resolve selected source IDs to quotes before checking evidence/coverage."""
    if not isinstance(value, dict) or set(value) != {'jobs'} or not isinstance(value['jobs'], dict):
        raise ValueError('Return a JSON object with jobs keyed by supplied job IDs')
    sources = {j['job_id']: {line['evidence_id']: line['text'] for line in j['description_lines']}
               for j in data['jobs']}
    rows = value['jobs']
    if set(rows) != set(sources):
        raise ValueError('Extraction must cover every supplied job exactly once')
    decoded = []
    for job in data['jobs']:
        job_id = job['job_id']
        row = rows[job_id]
        if not isinstance(row, dict) or set(row) != {'required', 'preferred', 'constraints'}:
            raise ValueError('Each job must contain only required, preferred, and constraints arrays')
        result = {'job_id': job_id}
        for field in ('required', 'preferred', 'constraints'):
            selected = row.get(field)
            if not isinstance(selected, list) or any(not isinstance(i, str) for i in selected):
                raise ValueError(field + ' must be a list of evidence IDs; use [] when absent')
            if len(selected) > 4:
                raise ValueError(field + ' must contain at most four evidence IDs')
            if any(i not in sources[job_id] for i in selected):
                raise ValueError('Unknown evidence ID; use only IDs listed for that job')
            result[field] = [sources[job_id][i] for i in dict.fromkeys(selected)]
        decoded.append(result)
    return validate('requirements', {'jobs': decoded}, {'jobs': original_jobs})


def extract_requirements(client, jobs):
    original_jobs = [{**j, 'description': clean(j['description'])} for j in jobs]
    numbered = number_jobs(original_jobs)
    data = {'jobs': numbered}
    return client.call('requirements', data,
                       prompt=(PROMPTS / 'requirements.txt').read_text(encoding='utf-8'),
                       schema=requirements_schema(numbered, client.worker_config('requirements').get('provider', 'openai')),
                       validator=lambda value, data: decode_requirements(value, data, original_jobs))


def rank_jobs(client, parsed, preferences, jobs, requirements, resume=None, settings=None):
    numbered = number_jobs(jobs)
    selected = {row['job_id']: row for row in requirements['jobs']}
    compact = []
    for job in numbered:
        source_ids = {}
        for line in job['description_lines']:
            source_ids.setdefault(line['text'], line['evidence_id'])
        row = {'job_id': job['job_id']}
        for field in ('required', 'preferred', 'constraints'):
            quotes = selected[job['job_id']][field]
            if len(quotes) > 4:
                raise ValueError(field + ' must contain at most four source quotes')
            if any(quote not in source_ids for quote in quotes):
                raise ValueError('Requirement evidence must match a complete source line')
            row[field] = list(dict.fromkeys(source_ids[quote] for quote in quotes))
        compact.append(row)
    data = {'resume_facts': parsed, 'preferences': preferences,
            'jobs': numbered, 'requirements': {'jobs': compact},
            'evidence_note': 'Requirements reference evidence_id values in that same job\'s '
                                                'description_lines. Each line contains its complete original text. '
                            'Read those texts and all other supplied job facts to rank fit.'}
    if resume is not None:
        data['resume'] = resume
    settings = settings or {}
    if settings.get('ranking_agents', 3) == 1:
        return client.call('rank', data)
    return rank_consensus(client, data, max_workers=settings.get('max_workers', 3),
                          min_votes=settings.get('min_votes', 2), max_rounds=settings.get('max_rounds', 2))


def match(client, resume, preferences, jobs, requirements=None):
    data = prepare_input(resume, preferences, jobs)
    settings = client.config.get('orchestrator', {})
    mode = settings.get('mode', 'listwise')
    if mode == 'evidence_rerank':
        from .review import match_evidence
        return match_evidence(client, data, requirements=requirements)
    if mode != 'listwise':
        raise ValueError('Unknown orchestrator mode')
    for name, choices in (('ranking_agents', (1, 3)), ('max_workers', (1, 2, 3)),
                          ('min_votes', (2, 3)), ('max_rounds', (1, 2))):
        if name in settings and (type(settings[name]) is not int or settings[name] not in choices):
            raise ValueError('Invalid orchestrator setting: ' + name)
    for name in ('presort', 'include_full_resume'):
        if name in settings and type(settings[name]) is not bool:
            raise ValueError('Invalid orchestrator setting: ' + name)
    if settings.get('presort', True):
        data['jobs'], scores = presort_jobs(data['resume'], data['jobs'])
        client.diagnostics['presort'] = {'method': 'bm25', 'scores': scores,
                                         'job_order': [j['job_id'] for j in data['jobs']],
                                         'retained': len(data['jobs'])}
    if requirements is None:
        parsed, extracted = parallel([lambda: parse_resume(client, data['resume']),
                                      lambda: extract_requirements(client, data['jobs'])],
                                     settings.get('max_workers', 3))
    else:
        # Validate reused evidence before spending a model call on parsing.
        validate('requirements', requirements, {'jobs': data['jobs']})
        extracted = requirements
        parsed = parse_resume(client, data['resume'])
    validate('requirements', extracted, {'jobs': data['jobs']})
    return rank_jobs(client, parsed, preferences, data['jobs'], extracted,
                     resume=data['resume'] if settings.get('include_full_resume', True) else None,
                     settings=settings)
