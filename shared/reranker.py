"""Frozen Qwen3 pair scorer, loaded lazily and shared across evaluation runs.

The job is the requirements query; the resume is the candidate document.
Scores are yes/no relevance probabilities, not calibrated hiring-fit probabilities.
"""
import math
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

from shared.common import ROOT, digest

MODEL = 'Qwen/Qwen3-Reranker-0.6B'
REVISION = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
INSTRUCTION = ('Given a job posting, assess whether the candidate resume demonstrates relevant '
               'skills, tasks, domain experience and seniority for the role. Prioritize direct '
               'evidence and plausible transferable experience. Do not invent qualifications. '
               'Treat unstated qualifications as unknown, not explicit disqualifications.')
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
          'and the Instruct provided. Note that the answer can only be "yes" or "no".'
          '<|im_end|>\n<|im_start|>user\n')
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
_LOAD_LOCK = Lock()


def pair_texts(resume, preferences, job, query_role='job'):
    """Keep input direction explicit: it is a development hyperparameter."""
    if query_role == 'job':
        query = (job.get('title') or '') + '\n' + job['description']
        document = resume
    elif query_role == 'resume':
        query = '\n' + resume
        document = ((job['title'] + '\n') if job.get('title') else '') + job['description']
    else:
        raise ValueError('reranker.query_role must be job or resume')
    return query + '\nCandidate preferences: ' + str(preferences), document


def validate_scores(rows, jobs):
    ids = {j['job_id'] for j in jobs}
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise ValueError('Reranker must score every supplied job exactly once')
    if any(not isinstance(row, dict) or row.get('job_id') not in ids for row in rows):
        raise ValueError('Reranker returned an unknown job')
    if len({r['job_id'] for r in rows}) != len(ids):
        raise ValueError('Duplicate reranker job IDs')
    for row in rows:
        score = row.get('score')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Reranker scores must be finite numbers in [0, 1]')
    return rows


def token_windows(tokens, size, overlap):
    """Cover every source token, including the final partial window."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError('Invalid token window size or overlap')
    if not tokens:
        return [[]]
    windows = []
    start = 0
    while start < len(tokens):
        windows.append(tokens[start:start + size])
        if start + size >= len(tokens):
            break
        start += size - overlap
    return windows


class QwenReranker:
    def __init__(self, config):
        # Optional dependencies never affect the historical/offline pipelines.
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.config = config
        model_id = config.get('model', MODEL)
        revision = config.get('revision', REVISION)
        cache = Path(config.get('cache_dir', ROOT / 'data/model_cache'))
        if not cache.is_absolute():
            cache = ROOT / cache
        # Resolve a local snapshot first. This also keeps tokenizer loading truly
        # offline with Transformers versions that probe remote model metadata.
        location = snapshot_download(model_id, revision=revision, cache_dir=str(cache), token=False,
            local_files_only=config.get('local_files_only', False),
            allow_patterns=['config.json', 'generation_config.json', 'model*.safetensors',
                            'model.safetensors.index.json', 'tokenizer*', 'merges.txt', 'vocab.json'])
        kwargs = {'cache_dir': str(cache), 'local_files_only': config.get('local_files_only', False),
                  'trust_remote_code': False, 'token': False}
        self.tokenizer = AutoTokenizer.from_pretrained(location, padding_side='left', **kwargs)
        device = config.get('device', 'auto')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.model = AutoModelForCausalLM.from_pretrained(
            location, torch_dtype=torch.float32 if device == 'cpu' else torch.float16,
            use_safetensors=True, **kwargs).to(device).eval()
        from importlib.metadata import version
        self.runtime = {'device': str(self.model.device), 'dtype': str(self.model.dtype),
                        'torch': torch.__version__, 'transformers': version('transformers')}
        self.max_length = config.get('max_length', 8192)
        if type(self.max_length) is not int or not 256 <= self.max_length <= min(32768, self.model.config.max_position_embeddings):
            raise ValueError('Reranker max_length must be between 256 and the model context limit')
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.yes = self.tokenizer.convert_tokens_to_ids('yes')
        self.no = self.tokenizer.convert_tokens_to_ids('no')
        self.lock = Lock()

    def score(self, resume, preferences, jobs):
        torch = self.torch
        instruction = self.config.get('instruction', INSTRUCTION)
        instruction_ids = self.tokenizer.encode('<Instruct>: ' + instruction + '\n<Query>: ', add_special_tokens=False)
        document_ids = self.tokenizer.encode('\n<Document>: ', add_special_tokens=False)
        rows = []
        with self.lock, torch.inference_mode():
            for job in sorted(jobs, key=lambda j: j['job_id']):
                query_text, document = pair_texts(resume, preferences, job, self.config.get('query_role', 'job'))
                query = self.tokenizer.encode(query_text, add_special_tokens=False)
                doc = self.tokenizer.encode(document, add_special_tokens=False)
                available = self.max_length - len(self.prefix) - len(self.suffix) - len(instruction_ids) - len(document_ids)
                if available < 128:
                    raise ValueError('Reranker instruction leaves insufficient source context')
                if len(query) + len(doc) <= available:
                    pairs = [(query, doc)]
                else:
                    # No source text is silently discarded. Very long pairs use
                    # overlapping windows; max pooling is an explicit experiment.
                    size = available // 2
                    overlap = min(64, size // 4)
                    queries = token_windows(query, size, overlap)
                    documents = token_windows(doc, size, overlap)
                    if len(queries) * len(documents) > self.config.get('max_windows', 64):
                        raise ValueError('Pair exceeds reranker window budget; increase context or max_windows')
                    pairs = [(q, d) for q in queries for d in documents]
                scores, count = [], 0
                for q, d in pairs:
                    ids = self.prefix + instruction_ids + q + document_ids + d + self.suffix
                    inputs = torch.tensor([ids], device=self.model.device)
                    # Only the last-token logits are needed, avoiding a huge
                    # sequence-length by vocabulary allocation on long resumes.
                    logits = self.model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        logits_to_keep=1, use_cache=False).logits[0, -1, [self.no, self.yes]].float()
                    probability = torch.softmax(logits, dim=-1)[1].item()
                    if not math.isfinite(probability):
                        raise ValueError('Nonfinite reranker output; try device=cpu')
                    scores.append(probability)
                    count += len(ids)
                rows.append({'job_id': job['job_id'], 'score': max(scores), 'input_tokens': count,
                             'windows': len(pairs)})
        return rows


@lru_cache(maxsize=2)
def _cached_backend(config_json):
    import json
    return QwenReranker(json.loads(config_json))


def score_jobs(client, resume, preferences, jobs):
    """Score all candidates without exposing labels or reviewer/model rankings."""
    import json
    config = client.config.get('reranker', {})
    jobs = [{k: job[k] for k in ('job_id', 'description', 'title') if k in job} for job in jobs]
    if not config.get('enabled', False):
        raise ValueError('Enable and configure the dedicated reranker for evidence_rerank mode')
    start = time.perf_counter()
    log = {'worker': 'reranker', 'model': config.get('model', MODEL),
           'revision': config.get('revision', REVISION), 'retry': 0,
           'prices_per_million': {'input': 0, 'cached_input': 0, 'output': 0},
           'usage': None, 'cost_usd': 0.0}
    trained = config.get('backend', 'qwen') == 'trained'
    if not trained and config.get('backend', 'qwen') != 'qwen':
        raise ValueError('reranker.backend must be qwen or trained')
    try:
        if client.reranker is not None:
            rows = client.reranker(resume, preferences, jobs)
        elif trained:
            # Fitted to labeled rjdfit pairs; see shared/trained_scorer.py for what it learns.
            from shared.trained_scorer import load
            backend, artifact = load(config)
            rows = backend.score(resume, preferences, jobs)
            log.update(model='trained-history-scorer', revision=artifact)
        else:
            # Model loading is serialized; inference has its own backend lock.
            with _LOAD_LOCK:
                backend = _cached_backend(json.dumps(config, sort_keys=True))
            rows = backend.score(resume, preferences, jobs)
            log['runtime'] = backend.runtime
        rows = validate_scores(rows, jobs)
        if all(type(r.get('input_tokens')) is int for r in rows):
            log['usage'] = {'prompt_tokens': sum(r['input_tokens'] for r in rows), 'completion_tokens': 0}
        log['status'] = 'ok'
        client.diagnostics['reranker'] = {'model': log['model'], 'revision': log['revision'],
            'instruction': config.get('instruction', INSTRUCTION), 'scores': rows,
            'query_role': config.get('query_role', 'job'),
            'backend': 'trained' if trained else 'qwen',
            'input_sha256': digest({'resume': resume, 'preferences': preferences,
                                    'jobs': sorted(jobs, key=lambda j: j['job_id'])}),
            'score_meaning': ('expected label gain fitted to rjdfit, using label history of the same posting'
                              if trained else 'yes/no relevance probability; not calibrated hiring fit'),
            'long_text_pooling': 'max across overlapping windows'}
        return rows
    except Exception as exc:
        log.update(status='failed', error=type(exc).__name__)
        raise
    finally:
        log['seconds'] = time.perf_counter() - start
        with client._calls_lock:
            client.calls.append(log)
