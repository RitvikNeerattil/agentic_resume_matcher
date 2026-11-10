"""Product adapter; research datasets and labels never enter the application."""
import json
import os
import re
from collections import Counter
from pathlib import Path
from .settings import ROOT

STOP = set('the and with for from that this your you are our have will can a an to in of on or as is be by at it we'.split())


def terms(text):
    return {t for t in re.findall(r'[a-z][a-z0-9+#.-]{1,}', text.lower()) if t not in STOP}


def demo_match(resume, preferences, jobs):
    """Explicit offline demo: deterministic text overlap, no LLM claims."""
    tokens = terms(resume)
    rows = []
    for job in jobs:
        overlap = sorted(tokens & terms(job['description']))
        score = len(overlap) / max(1, len(terms(job['description'])))
        rows.append((score, job['job_id'], overlap))
    rows.sort(key=lambda row: (-row[0], row[1]))
    by_id = {j['job_id']: j for j in jobs}
    return [{**by_id[jid], 'rank': index + 1,
             'explanation': ('Shared terms include ' + ', '.join(overlap[:6]) + '.') if overlap else
                            'Little direct wording overlap was found. Review the full description.',
             'strengths': overlap[:5], 'gaps': [], 'review_status': 'Text overlap only',
             'findings': []}
            for index, (_, jid, overlap) in enumerate(rows[:5])]


def live_match(resume, preferences, jobs, stage=lambda value: None, client_factory=None):
    from shared.common import Client
    from orchestrator import match
    from single_agent import match as single_match
    path = os.getenv('MATCH_CONFIG', str(ROOT / 'shared/reranker_4b_experiment.json'))
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if config.get('provider') == 'ollama' and os.getenv('OLLAMA_BASE_URL'):
        config['base_url'] = os.environ['OLLAMA_BASE_URL']
    if os.getenv('RERANKER_CACHE_DIR'):
        config.setdefault('reranker', {})['cache_dir'] = os.environ['RERANKER_CACHE_DIR']
    client = (client_factory or Client)(config)
    stage('Reviewing your experience and comparing every job')
    pipeline = single_match if preferences['pipeline'] == 'single' else match
    # The research matcher consumes title/description. Include the operator's
    # posting metadata in the source text so preference reviews can see it too.
    inputs = [{'job_id': job['job_id'], 'title': job['title'], 'description': '\n'.join([
        job['title'], 'Company: ' + job['company'], 'Location: ' + job['location'],
        'Work style: ' + job['work_type'], 'Listed salary: ' + (job['salary'] or 'Not specified'),
        '', job['description']])} for job in jobs]
    output = pipeline(client, resume, {k: v for k, v in preferences.items() if k != 'pipeline'}, inputs)
    by_id = {j['job_id']: j for j in jobs}
    reviews = client.diagnostics.get('pair_reviews', {})
    results = []
    for i, row in enumerate(output['matches']):
        jid = row['job_id']
        assessments = reviews.get(jid, {})
        fits = Counter(r['fit'] for r in assessments.values() if r['fit'] != 'unknown')
        findings = []
        seen = set()
        for review in assessments.values():
            for finding in review.get('findings', []):
                key = (finding['criterion'].lower(), finding['status'])
                if key in seen:
                    continue
                seen.add(key)
                findings.append({'criterion': finding['criterion'], 'status': finding['status'],
                                 'resume_quotes': finding.get('resume_quotes', [])[:2],
                                 'job_quotes': finding.get('job_quotes', [])[:2]})
        known = sum(fits.values())
        status = ('Reviewers differ' if len(fits) > 1 else
                  f'{known} source-grounded review' + ('s' if known != 1 else '') if known else
                  'More evidence needed')
        results.append({**by_id[jid], **row, 'rank': i + 1,
                        'strengths': [f['criterion'] for f in findings if f['status'] == 'supported'][:4],
                        'gaps': [f['criterion'] for f in findings if f['status'] != 'supported'][:4],
                        'review_status': status, 'findings': findings[:12]})
    return results
