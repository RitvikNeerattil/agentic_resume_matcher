"""Independent, source-cited pair reviews and deterministic relevance fusion."""
from collections import Counter

from shared.common import ROOT, clean, validate_rank

FIT = {'poor': 0.0, 'potential': .5, 'good': 1.0, 'unknown': None}
ROLES = ('skills', 'requirements', 'evidence')

# Ollama enforces the schema while generating, so a tight cap cuts the model off mid-word.
REVIEW_EXPLANATION_LIMIT = 600


def source_data(resume, preferences, job, parsed=None, requirements=None):
    """Whitelist source fields: no labels, model scores, ranks or peer opinions."""
    lines = lambda text, prefix: [{'id': f'{prefix}{i:03}', 'text': line.strip()}
                                 for i, line in enumerate((line for line in clean(text).splitlines() if line.strip()), 1)]
    data = {'resume_lines': lines(resume, 'L'), 'preferences': preferences,
            'job': {'job_id': job['job_id'], 'title': job.get('title') or '',
                    'description_lines': lines(job['description'], 'E')}}
    if parsed is not None:
        data['resume_facts'] = parsed
    if requirements is not None:
        data['selected_requirements'] = {k: requirements[k] for k in ('required', 'preferred', 'constraints')}
    return data


def review_schema(data, provider):
    def selection(prefix, sources, minimum=0):
        item = {'type': 'string', 'enum': [line['id'] for line in sources]} if provider == 'ollama' else {
            'type': 'string', 'pattern': '^' + prefix + '[0-9]{3,}$'}
        return {'type': 'array', 'items': item, 'minItems': minimum, 'maxItems': 2}
    finding = {'type': 'object', 'properties': {
        'criterion': {'type': 'string', 'minLength': 1, 'maxLength': 180},
        'status': {'type': 'string', 'enum': ['supported', 'contradicted', 'unknown']},
        'resume_ids': selection('L', data['resume_lines']),
        'job_ids': selection('E', data['job']['description_lines'], 1)},
        'required': ['criterion', 'status', 'resume_ids', 'job_ids'], 'additionalProperties': False}
    return {'type': 'object', 'properties': {
        'fit': {'type': 'string', 'enum': list(FIT)},
        'findings': {'type': 'array', 'items': finding, 'minItems': 1, 'maxItems': 4},
        # Room to finish a sentence; the final match explanation is shortened to 300 at a boundary.
        'explanation': {'type': 'string', 'minLength': 1, 'maxLength': REVIEW_EXPLANATION_LIMIT}},
        'required': ['fit', 'findings', 'explanation'], 'additionalProperties': False}


def validate_review(value, data):
    if not isinstance(value, dict) or set(value) != {'fit', 'findings', 'explanation'} or value.get('fit') not in FIT:
        raise ValueError('Return fit, findings and explanation using the review schema')
    explanation = value['explanation']
    if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > REVIEW_EXPLANATION_LIMIT:
        raise ValueError(f'Review explanation must contain 1 to {REVIEW_EXPLANATION_LIMIT} characters')
    findings = value['findings']
    if not isinstance(findings, list) or not 1 <= len(findings) <= 4:
        raise ValueError('Review must contain one to four decisive findings')
    resume = {line['id']: line['text'] for line in data['resume_lines']}
    job = {line['id']: line['text'] for line in data['job']['description_lines']}
    decoded, notes = [], []
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != {'criterion', 'status', 'resume_ids', 'job_ids'}:
            raise ValueError('Invalid review finding')
        if not isinstance(finding['criterion'], str) or not finding['criterion'].strip() or len(finding['criterion']) > 180:
            raise ValueError('Invalid review criterion')
        if finding['status'] not in ('supported', 'contradicted', 'unknown'):
            raise ValueError('Invalid finding status')
        for field, sources in (('resume_ids', resume), ('job_ids', job)):
            ids = finding[field]
            if not isinstance(ids, list) or len(ids) > 2 or any(not isinstance(i, str) or i not in sources for i in ids):
                raise ValueError('Review citations must use this pair\'s original source IDs')
            if len(set(ids)) != len(ids):
                raise ValueError('Do not repeat citation IDs')
        if not finding['job_ids']:
            raise ValueError('Every finding must cite a job requirement or task')
        if finding['status'] != 'unknown' and not finding['resume_ids']:
            # Treat the model's ungrounded claim as an abstention. Do not invent
            # a source citation, enforce a missing qualification, or trust its
            # final grade after a demonstrably unsupported inference.
            notes.append('Uncited ' + finding['status'] + ' claim changed to unknown: ' + finding['criterion'])
            finding = {**finding, 'status': 'unknown'}
        decoded.append({**finding, 'resume_quotes': [resume[i] for i in finding['resume_ids']],
                        'job_quotes': [job[i] for i in finding['job_ids']]})
    statuses = {f['status'] for f in decoded}
    if value['fit'] in ('good', 'potential') and 'supported' not in statuses:
        notes.append('Positive verdict without a supported finding changed to unknown')
    if value['fit'] == 'poor' and 'contradicted' not in statuses:
        notes.append('Poor verdict without a source-grounded mismatch changed to unknown')
    if notes:
        return {'fit': 'unknown', 'findings': decoded,
                'explanation': 'Insufficient source evidence to verify this assessment; unstated qualifications remain unknown.',
                'validation_notes': notes}
    return {**value, 'findings': decoded}


def review_pair(client, role, data):
    prompt = (ROOT / 'shared/review.txt').read_text(encoding='utf-8')
    prompt += '\n' + (ROOT / 'orchestrator/prompts' / f'review_{role}.txt').read_text(encoding='utf-8')
    worker = 'review_' + role
    return client.call(worker, data, prompt=prompt, validator=validate_review,
                       schema=review_schema(data, client.worker_config(worker).get('provider', 'openai')))


def review_signal(reviews, min_votes):
    """Unknown is an abstention. Disagreement cannot force a positive or negative adjustment."""
    known = [FIT[row['fit']] for row in reviews.values() if FIT[row['fit']] is not None]
    positive = sum(value > 0 for value in known)
    negative = sum(value == 0 for value in known)
    if positive == negative or max(positive, negative) < min_votes:
        return None
    return sum(known) / len(known)


def fused_rows(scores, assessments, weight, min_votes, normalization='probability'):
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
        raise ValueError('review_weight must be a finite number in [0, 1]')
    if normalization not in ('probability', 'percentile'):
        raise ValueError('Unknown reranker score normalization')
    ordered = sorted(scores, key=lambda row: (row['score'], row['job_id']))
    normalized = {row['job_id']: row['score'] for row in scores}
    if normalization == 'percentile':
        # Average tied ranks. This avoids mixing tiny, uncalibrated yes/no
        # probabilities with reviewer grades on a completely different scale.
        for index, row in enumerate(ordered):
            positions = [i for i, other in enumerate(ordered) if other['score'] == row['score']]
            normalized[row['job_id']] = (sum(positions) / len(positions)) / (len(ordered) - 1) if len(ordered) > 1 else .5
    rows = []
    for pair in scores:
        signal = review_signal(assessments.get(pair['job_id'], {}), min_votes)
        base = normalized[pair['job_id']]
        final = base if signal is None else (1 - weight) * base + weight * signal
        rows.append({'job_id': pair['job_id'], 'reranker_score': pair['score'],
                     'normalized_score': base, 'review_score': signal, 'final_score': final})
    return sorted(rows, key=lambda row: (-row['final_score'], row['job_id']))


def shorten(text, limit=300):
    """Fit text to limit, ending on a full sentence where possible, never mid-word."""
    text = ' '.join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(mark) for mark in ('. ', '! ', '? '))
    if end >= limit // 2:
        return cut[:end + 1]
    if text[limit] == ' ':
        cut = cut.rstrip()
    elif ' ' in cut:
        cut = cut[:cut.rfind(' ')]
    return cut[:limit - 1].rstrip(' ,;:-') + '…'


def finish(client, jobs, scores, assessments, *, min_votes, weight=None):
    if weight is None:
        weight = client.config.get('fusion', {}).get('review_weight', .25)
    normalization = client.config.get('fusion', {}).get('score_normalization', 'probability')
    rows = fused_rows(scores, assessments, weight, min_votes, normalization)
    matches = []
    for row in rows[:5]:
        reviews = assessments.get(row['job_id'], {})
        if reviews:
            counts = Counter(review['fit'] for review in reviews.values())
            # Stable role priority resolves explanation ties; contradictory
            # assessments are disclosed rather than silently hidden.
            chosen = min(reviews.items(), key=lambda item: (-counts[item[1]['fit']], item[0]))[1]
            explanation = chosen['explanation']
            if len({review['fit'] for review in reviews.values()} - {'unknown'}) > 1:
                explanation = 'Reviewers differ on fit. ' + explanation
        else:
            explanation = 'Semantic relevance to the supplied resume; qualifications have not been independently verified.'
        matches.append({'job_id': row['job_id'], 'explanation': shorten(explanation)})
    client.diagnostics['pair_reviews'] = assessments
    client.diagnostics['fusion'] = {'review_weight': weight, 'min_votes': min_votes,
                                    'score_normalization': normalization, 'rows': rows}
    return validate_rank({'matches': matches}, {'jobs': jobs})
