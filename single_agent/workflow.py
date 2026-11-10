"""Rank a cleaned resume and all candidate jobs in one LLM call."""

from shared.common import prepare_input


def match(client, resume, preferences, jobs):
    data = prepare_input(resume, preferences, jobs)
    mode = client.config.get('single_agent', {}).get('mode', 'listwise')
    if mode == 'evidence_rerank':
        from orchestrator.review import match_evidence
        return match_evidence(client, data, single=True)
    if mode != 'listwise':
        raise ValueError('Unknown single-agent mode')
    return client.call('baseline', data)
