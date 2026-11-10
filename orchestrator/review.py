"""Rerank all candidates, collect blind pair reviews, then fuse supported assessments."""
from shared.assessment import ROLES, finish, fused_rows, review_pair, source_data, review_signal
from shared.reranker import score_jobs
from .consensus import parallel


def match_evidence(client, data, requirements=None, single=False):
    settings = client.config.get('single_agent' if single else 'orchestrator', {})
    workers = settings.get('max_workers', 3)
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError('max_workers must be 1, 2 or 3')
    reviewer_count = 1 if single else settings.get('reviewer_count', 3)
    if type(reviewer_count) is not int or reviewer_count not in (1, 3):
        raise ValueError('reviewer_count must be 1 or 3')
    roles = ('overall',) if reviewer_count == 1 else ROLES
    votes = 1 if reviewer_count == 1 else settings.get('agreement_votes', 2)
    if type(votes) is not int or not 1 <= votes <= len(roles) or (reviewer_count == 3 and votes < 2):
        raise ValueError('Specialized reviews require two or three agreement votes')
    max_audits = 0 if single else settings.get('max_adjudications', 2)
    if type(max_audits) is not int or not 0 <= max_audits <= 10:
        raise ValueError('max_adjudications must be between 0 and 10')
    # Validate fusion settings before starting any inference.
    weight = settings.get('review_weight', client.config.get('fusion', {}).get('review_weight', .25))
    normalization = client.config.get('fusion', {}).get('score_normalization', 'probability')
    fused_rows([], {}, weight, votes, normalization)
    jobs = sorted([{key: job[key] for key in ('job_id', 'description', 'title') if key in job}
                   for job in data['jobs']], key=lambda job: job['job_id'])
    enabled = settings.get('reviews_enabled', True)
    if type(enabled) is not bool:
        raise ValueError('reviews_enabled must be a boolean')
    if not enabled:
        scores = score_jobs(client, data['resume'], data['preferences'], jobs)
        return finish(client, jobs, scores, {}, min_votes=votes, weight=0.0)
    if single:
        parsed = extracted = None
        scores = score_jobs(client, data['resume'], data['preferences'], jobs)
    else:
        from .workflow import parse_resume, extract_requirements
        from .validation import validate
        if requirements is not None:
            validate('requirements', requirements, {'jobs': jobs})
        tasks = [lambda: score_jobs(client, data['resume'], data['preferences'], jobs),
                 lambda: parse_resume(client, data['resume'])]
        if requirements is None:
            tasks.append(lambda: extract_requirements(client, jobs))
        results = parallel(tasks, workers)
        scores, parsed = results[:2]
        extracted = requirements if requirements is not None else results[2]
        validate('requirements', extracted, {'jobs': jobs})
    selected = {row['job_id']: row for row in extracted['jobs']} if extracted else {}
    payloads = {job['job_id']: source_data(data['resume'], data['preferences'], job,
                                         parsed, selected.get(job['job_id'])) for job in jobs}
    tasks, keys = [], []
    # Every candidate is reviewed. No shortlist cutoff can discard a good match.
    for job in jobs:
        for role in roles:
            jid = job['job_id']
            keys.append((jid, role))
            tasks.append(lambda role=role, jid=jid: review_pair(client, role, payloads[jid]))
    values = parallel(tasks, workers)
    assessments = {job['job_id']: {} for job in jobs}
    for (jid, role), value in zip(keys, values):
        assessments[jid][role] = value
    # Preserve initial independent reviews even when a subsequent call fails.
    client.diagnostics['pair_reviews'] = assessments
    if max_audits:
        preliminary = fused_rows(scores, assessments, weight, votes, normalization)
        boundary = preliminary[4]['final_score']
        disputed = [row for row in preliminary if (
            review_signal(assessments[row['job_id']], votes) is None or
            {'good', 'poor'} <= {value['fit'] for value in assessments[row['job_id']].values()})]
        disputed.sort(key=lambda row: (abs(row['final_score'] - boundary), row['job_id']))
        chosen = [row['job_id'] for row in disputed[:max_audits]]
        audited = parallel([lambda jid=jid: review_pair(client, 'adjudicator', payloads[jid]) for jid in chosen], workers)
        for jid, value in zip(chosen, audited):
            assessments[jid]['adjudicator'] = value
        client.diagnostics['adjudication'] = {'job_ids': chosen, 'blind': True, 'max_jobs': max_audits}
    return finish(client, jobs, scores, assessments, min_votes=votes, weight=weight)
