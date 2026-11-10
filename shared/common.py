"""Shared API client, accounting, input cleanup and top-five output contract."""
import hashlib
import json
import os
import time
from threading import Lock
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_api_key():
    """Read only OPENAI_API_KEY from the git-ignored .env, without executing it."""
    if os.environ.get('OPENAI_API_KEY'):
        return
    path = ROOT / '.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            name, separator, value = line.partition('=')
            if separator and name.strip() == 'OPENAI_API_KEY':
                value = value.strip().strip('\"\'')
                if value:
                    os.environ['OPENAI_API_KEY'] = value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def clean(text):
    return '\n'.join(line.rstrip() for line in text.replace('\r\n', '\n').replace('\r', '\n').splitlines()).strip()


def prepare_input(resume, preferences, jobs):
    if not isinstance(resume, str) or not clean(resume):
        raise ValueError('Supply a nonempty resume')
    if len(jobs) < 5:
        raise ValueError('Supply at least five jobs')
    ids = [j.get('job_id') for j in jobs]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Supply distinct nonempty job IDs')
    if any(not isinstance(j.get('description'), str) or not clean(j['description']) for j in jobs):
        raise ValueError('Supply nonempty job descriptions')
    return {'resume': clean(resume), 'preferences': preferences,
            'jobs': [{**j, 'description': clean(j['description'])} for j in jobs]}


def validate_rank(value, data):
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    matches = value.get('matches', [])
    if not isinstance(matches, list) or any(not isinstance(m, dict) for m in matches):
        raise ValueError('Expected a matches array of objects')
    ids = [m.get('job_id') for m in matches]
    allowed = {j['job_id'] for j in data['jobs']}
    if len(ids) != 5 or len(set(ids)) != 5 or not set(ids) <= allowed:
        raise ValueError('Expected five distinct valid job IDs')
    if any(not isinstance(m.get('explanation'), str) or not m['explanation'].strip()
           or len(m['explanation']) > 300 for m in matches):
        raise ValueError('Missing explanation')
    return value


def ranking_schema(jobs):
    """Use the same five-result output constraints for both pipelines."""
    return {'type': 'object', 'properties': {'matches': {
        'type': 'array', 'minItems': 5, 'maxItems': 5,
        'items': {'type': 'object', 'properties': {
            'job_id': {'type': 'string', 'enum': [job['job_id'] for job in jobs]},
            'explanation': {'type': 'string', 'minLength': 1, 'maxLength': 300}},
            'required': ['job_id', 'explanation'], 'additionalProperties': False}}},
        'required': ['matches'], 'additionalProperties': False}


class Client:
    def __init__(self, config, transport=None, reranker=None):
        self.config = config
        self.transport = transport
        self.reranker = reranker
        self.calls = []
        self.diagnostics = {}
        self._calls_lock = Lock()

    def worker_config(self, worker):
        """Allow stage-specific models, with their own prices and context settings."""
        family = 'rank' if worker.startswith('rank_') else ('review' if worker.startswith('review_') else worker)
        overrides = self.config.get('worker_overrides', {})
        config = dict(self.config)
        for override in (overrides.get(family, {}), overrides.get(worker, {}) if family != worker else {}):
            # A model override must declare its prices; otherwise cost accounting
            # would silently bill a stronger model at the base model's rate.
            if override.get('model', config['model']) != config['model'] and 'prices_per_million' not in override:
                raise ValueError('A worker model override must include prices_per_million')
            for key, value in override.items():
                config[key] = {**config[key], **value} if key == 'output_limits' else value
        return config

    def request(self, payload, config=None):
        config = config or self.config
        if config.get('provider') == 'ollama':
            body = {'model': payload['model'], 'messages': payload['messages'],
                    'format': payload['response_format'].get('json_schema', {}).get('schema', 'json'),
                    'stream': False, 'keep_alive': '30m',
                    'truncate': False, 'shift': False,
                    **({'think': config['think']} if 'think' in config else {}),
                    'options': {'temperature': payload['temperature'],
                                'num_ctx': config['context_tokens'],
                                'num_predict': payload['max_completion_tokens'],
                                'seed': config['seed']}}
            request = urllib.request.Request(config['base_url'].rstrip('/') + '/api/chat',
                data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=config.get('timeout_seconds', 1800)) as response:
                raw = json.load(response)
            # Normalize the response while preserving the original server counters.
            usage = None
            if 'prompt_eval_count' in raw and 'eval_count' in raw:
                usage = {'prompt_tokens': raw['prompt_eval_count'], 'completion_tokens': raw['eval_count'],
                         'prompt_tokens_details': {'cached_tokens': raw.get('prompt_eval_cached_count', 0)}}
            return {'model': raw['model'], 'usage': usage,
                    'choices': [{'finish_reason': raw.get('done_reason'), 'message': raw['message']}],
                    'ollama_response': raw}
        load_api_key()
        key = os.environ.get('OPENAI_API_KEY')
        if not key:
            raise ValueError('Set OPENAI_API_KEY before live execution')
        request = urllib.request.Request('https://api.openai.com/v1/chat/completions',
            data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    def call(self, worker, data, *, prompt=None, validator=validate_rank, schema=None):
        config = self.worker_config(worker)
        family = 'rank' if worker.startswith('rank_') else ('review' if worker.startswith('review_') else worker)
        if prompt is None:
            prompt = (ROOT / 'shared/rank.txt').read_text(encoding='utf-8')
        if schema is None and family in ('rank', 'baseline'):
            schema = ranking_schema(data['jobs'])
        retry_hint = ''
        for attempt in range(2):
            start = time.perf_counter()
            log = {'worker': worker, 'retry': attempt, 'model': config['model'],
                   'prices_per_million': config['prices_per_million'], 'usage': None, 'cost_usd': None}
            try:
                payload = {'model': config['model'], 'temperature': config['temperature'],
                    'max_completion_tokens': config['output_limits'].get(worker, config['output_limits'][family]), 'store': False,
                    'service_tier': 'default',
                    'response_format': ({'type': 'json_schema', 'json_schema': {
                        'name': worker, 'strict': True, 'schema': schema}}
                        if schema is not None else {'type': 'json_object'}),
                    'messages': [{'role': 'system', 'content': prompt + retry_hint}, {'role': 'user', 'content': json.dumps(data)}]}
                response = self.transport(payload) if self.transport else self.request(payload, config)
                log['raw_response'] = response
                usage = response.get('usage')
                log['usage'] = usage
                if usage:
                    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
                    prices = config['prices_per_million']
                    log['cost_usd'] = ((usage['prompt_tokens'] - cached) * prices['input'] + cached * prices['cached_input'] + usage['completion_tokens'] * prices['output']) / 1e6
                choice = response['choices'][0]
                if choice['finish_reason'] != 'stop':
                    raise ValueError('Incomplete model output')
                value = validator(json.loads(choice['message']['content']), data)
                log['status'] = 'ok'
                return value
            except Exception as exc:
                # HTTP error bodies can contain sensitive request data; retain only type.
                log['status'] = 'failed'
                log['error'] = type(exc).__name__
                if isinstance(exc, ValueError):
                    log['error_detail'] = str(exc)
                    retry_hint = '\nPrevious output failed validation: ' + str(exc) + '. Correct the JSON using only the supplied input.'
                if hasattr(exc, 'code'):
                    log['http_status'] = exc.code
                if attempt == 1:
                    raise
            finally:
                log['seconds'] = time.perf_counter() - start
                with self._calls_lock:
                    self.calls.append(log)
