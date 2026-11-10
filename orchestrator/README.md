# Orchestrated resume-to-job matching

The accuracy pipeline presorts jobs, extracts evidence in parallel, and requires agreement among three ranking reviewers. The historical three-call architecture remains available through the older experiment configs. The new pipeline has no held-out accuracy measurements yet; see the [main README](../README.md) for the historical results and evaluation commands.

| Component | Purpose |
|---|---|
| [`workflow.py`](workflow.py) | Input checks, presorting, extraction and ranking control. |
| [`consensus.py`](consensus.py) | Bounded parallel calls, independent ballots, majority support and rank fusion. |
| [`validation.py`](validation.py) | Resume evidence and complete job-extraction checks. |
| [`prompts/`](prompts/) | Evidence extraction and three reviewer perspectives. |
| [`../shared/presort.py`](../shared/presort.py) | Deterministic, label-blind BM25 ordering that retains every candidate. |
| [`../shared/rank.txt`](../shared/rank.txt) | Core rubric shared with the one-call baseline. |

## How it works

1. **Presort.** BM25 compares resume terms with job titles/descriptions, including tokens such as C++, C# and .NET. It reorders complete jobs and never removes a candidate. Scores stay in diagnostics and are not shown to reviewers. Job IDs break ties deterministically. This is lexical ordering, not a semantic fit score.
2. **Extract evidence concurrently.** The resume parser selects numbered source lines for at most 15 skills, 6 education entries and 10 experience entries. In parallel, one batched requirement extractor covers every job, selecting up to four source IDs each for required, preferred and constraint evidence. The controller restores exact source text and validates evidence and job coverage. Neither worker depends on the other's output.
3. **Rank independently.** Skills, constraints and overall reviewers each rank five jobs. Every reviewer sees the full original resume, parsed facts, preferences, selected evidence and complete postings. The full resume takes precedence over extracted facts. Reviewers share the same core rubric, with different areas of attention and rotated candidate orders. Initial ballots do not expose peer responses.
4. **Require support.** Every final job must appear in at least two reviewers' top-five lists. Candidates meeting the support threshold are ordered by reciprocal rank fusion, `sum(1 / (60 + rank))`, over all ballots; job ID breaks ties. The explanation comes from the reviewer that ranked that job highest, with role order breaking explanation ties. The result always contains exactly five distinct valid IDs. Agreement covers candidate membership, not exact ordering or explanation wording.
5. **Resolve disagreements within a bound.** If fewer than five jobs have support, reviewers get the original evidence and previous ballots for one reconciliation round. Peer claims are not source evidence. Only the new round's ballots count. If five jobs still lack support, `ConsensusError` is raised, diagnostics retain both rounds, and evaluation scores the failed run zero. No arbitrary fallback fills missing results.

The three reviewers use the same frozen model by default; their errors can be correlated. Majority agreement is a consistency check, not independent evidence of accuracy. Set `min_votes: 3` to require unanimous candidate membership, at the cost of more failures.

## Use and settings

```python
from orchestrator import match
output = match(client, resume_text, preferences, jobs)
# {"matches": [{"job_id": "D001", "explanation": "..."}, ... five in total]}
```

Supply a nonempty resume and at least five jobs, each with a distinct nonempty `job_id` and nonempty `description`. `preferences` can be `{}`. `requirements=` reuses validated extraction from `extract_requirements`; it must cover the entire supplied pool and cite complete original lines.

The new [`accuracy_4b_experiment.json`](../shared/accuracy_4b_experiment.json) and [`accuracy_14b_experiment.json`](../shared/accuracy_14b_experiment.json) profiles specify:

```json
{
  "orchestrator": {
    "presort": true,
    "include_full_resume": true,
    "ranking_agents": 3,
    "min_votes": 2,
    "max_rounds": 2,
    "max_workers": 3
  }
}
```

These are also the defaults when `orchestrator` settings are absent. Supported values are 1 or 3 ranking agents, 2 or 3 minimum votes, 1 or 2 total voting rounds, and 1–3 concurrent requests. One-ranker mode bypasses consensus. The older `experiment.json`, `local_experiment.json` and `local_14b_experiment.json` explicitly select sequential extraction, one ranker, no presort and parsed-resume-only context. Revised prompts and parser bounds still apply to those configs, so they do not reproduce historical results without the historical code/prompt snapshots.

A successful accuracy run normally uses five model calls: two extractors and three reviewers. Reconciliation adds three calls. Each call allows one validation/request retry, and every attempt retains usage, time and cost, including failures. Reused requirements save one extraction call. With one ranker and no reuse, the workflow takes three calls.

`client.diagnostics` records presort scores/order and consensus ballots/support per round. The evaluator saves these in `runs.jsonl`; raw text remains git-ignored. `client.calls` records actual worker/model identity and token prices. Parallel workers finish before the workflow returns or raises, so failure logs include all in-flight attempts. Requests may still be serialized by the inference server, and concurrent model contexts increase memory use. Set `max_workers: 1` to compare serial execution. Parallelism does not reduce tokens.

Local requests disable input truncation and context shifting. Context overflow and exhausted retries remain visible failures. Per-worker model overrides, paired comparisons and ablation commands are documented in [shared/README.md](../shared/README.md).

## Run and test

From the repository root:

```sh
python3 -m unittest discover -s shared -p 'test_*.py'
python3 -m shared.rjdfit_eval run --config shared/accuracy_4b_experiment.json --split dev --output results/accuracy_dev --execute
```

Offline tests cover source evidence, preserved candidates, disagreement and failure behavior, actual concurrency using barriers, per-worker billing, benchmark pairing and resume compatibility. Fake responses verify mechanics; they are not accuracy evidence.
