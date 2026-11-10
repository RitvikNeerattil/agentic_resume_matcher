"""Independent ranking ballots with bounded reconciliation and explicit support."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from shared.common import ROOT, validate_rank

ROLES = ('skills', 'constraints', 'overall')
PROMPTS = Path(__file__).resolve().parent / 'prompts'


class ConsensusError(ValueError):
    """The rankers could not support five candidates by the required majority."""


def parallel(tasks, max_workers):
    """Wait for all submitted work, including failed calls, before returning logs."""
    if max_workers == 1:
        return [task() for task in tasks]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(task) for task in tasks]
        return [future.result() for future in futures]


def aggregate(ballots, jobs, min_votes=2):
    """Require support for every result, then use reciprocal rank to order it."""
    support, scores, explanations = {}, {}, {}
    for ballot in ballots:
        validate_rank(ballot, {'jobs': jobs})
        for position, row in enumerate(ballot['matches'], 1):
            jid = row['job_id']
            support[jid] = support.get(jid, 0) + 1
            scores[jid] = scores.get(jid, Fraction()) + Fraction(1, 60 + position)
            # Use the explanation from the ballot ranking this job highest.
            if jid not in explanations or position < explanations[jid][0]:
                explanations[jid] = (position, row['explanation'])
    eligible = [jid for jid in support if support[jid] >= min_votes]
    eligible.sort(key=lambda jid: (-scores[jid], jid))
    if len(eligible) < 5:
        return None, support
    return {'matches': [{'job_id': jid, 'explanation': explanations[jid][1]}
                        for jid in eligible[:5]]}, support


def rank_consensus(client, data, *, max_workers=3, min_votes=2, max_rounds=2):
    base_prompt = (ROOT / 'shared/rank.txt').read_text(encoding='utf-8')
    previous = None
    history = client.diagnostics.setdefault('consensus', [])
    for round_index in range(max_rounds):
        tasks = []
        for index, role in enumerate(ROLES):
            # Different input orders reduce shared position bias. Ballots remain
            # independent in round one; no lexical scores or peer votes are shown.
            jobs = data['jobs']
            shift = index * len(jobs) // len(ROLES)
            ordered = jobs[shift:] + jobs[:shift]
            payload = {**data, 'jobs': ordered, 'consensus_round': round_index + 1}
            requirements = {row['job_id']: row for row in data['requirements']['jobs']}
            payload['requirements'] = {'jobs': [requirements[job['job_id']] for job in ordered]}
            if previous is not None:
                payload['previous_ballots'] = previous
            prompt = base_prompt + '\n' + (PROMPTS / f'rank_{role}.txt').read_text(encoding='utf-8')
            tasks.append(lambda role=role, payload=payload, prompt=prompt:
                         client.call('rank_' + role, payload, prompt=prompt))
        ballots = parallel(tasks, max_workers)
        result, support = aggregate(ballots, data['jobs'], min_votes)
        history.append({'round': round_index + 1, 'min_votes': min_votes,
                        'ballots': dict(zip(ROLES, ballots)), 'support': support,
                        'accepted': result is not None})
        if result is not None:
            return validate_rank(result, data)
        previous = dict(zip(ROLES, ballots))
    raise ConsensusError('Ranking agents did not agree on five jobs; no unsupported fallback returned')
