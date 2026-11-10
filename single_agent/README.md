# Single-agent matching pipelines

The current comparison uses **one LLM reviewer role applied independently to each resume–job pair**, alongside the same frozen reranker used by the orchestrator. The historical one-call listwise baseline remains available. These are different experimental variants; their results must be labeled accordingly.

## Current shared-reranker pipeline

With [`shared/reranker_4b_experiment.json`](../shared/reranker_4b_experiment.json) or [`shared/reranker_14b_experiment.json`](../shared/reranker_14b_experiment.json):

1. Score every posting against the full resume with the pinned Qwen3-Reranker-0.6B model.
2. Apply one overall reviewer to each pair, using the same core review rubric as the orchestrator. The reviewer sees source lines and preferences, with no model score, rank, peer assessment or dataset label.
3. Validate source citations, preserve unknown qualifications as unknown, and combine the assessment with normalized semantic relevance.
4. Return exactly five distinct valid job IDs with short explanations.

The single-agent and orchestrated variants share the candidate pool, original texts, reranker revision/instruction, reviewer base model, fit-grade mapping, score normalization and default fusion weight. Each receives the same development calibration grid. The single-agent variant has one assessment per pair; the orchestrator adds separate extraction and specialized reviews with an agreement check and bounded blind dispute audits. An orchestrator advantage must come from measured improvements.

For N jobs, this mode uses one neural scoring operation and N LLM calls, plus any logged per-call retries. `max_workers` permits overlapping calls from the same reviewer role. It does not create additional reviewer roles. The reranker and reviewer model are both frozen; no model-weight fine-tuning is performed.

```python
from single_agent import match
output = match(client, resume_text, preferences, jobs)
```

Supply at least five jobs with distinct nonempty `job_id` values and nonempty descriptions. The output contract is unchanged.

```sh
pip install -r requirements-reranker.txt
python3 -m shared.rjdfit_eval run --config shared/reranker_4b_experiment.json \
  --architectures both --split dev --output results/pair_dev --execute
python3 -m shared.rjdfit_eval summarize results/pair_dev --split dev
```

The target is nDCG@5 >= 0.80 for each pipeline, with higher orchestrator performance as a hypothesis. This is normalized ranking quality, not 80% classification accuracy. The target is not a measured result. See [shared evaluation instructions](../shared/README.md) for calibration and paired target reporting.

## Historical one-call baseline

When `single_agent.mode` is absent or `listwise`, one model call reads the cleaned resume, preferences and every candidate posting. [`workflow.py`](workflow.py) uses the shared ranking prompt, five-item schema, validation and usage accounting. An invalid response or request failure permits one logged retry. No neural reranker or per-pair review is used.

Use the older `shared/local_experiment.json`, `shared/local_14b_experiment.json`, `shared/experiment.json` or `shared/accuracy_*_experiment.json` profiles for this comparison. Cloud execution requires its API key and charges token fees. Historical figures used their archived prompt/code snapshots.

The [main README](../README.md) distinguishes current targets from recorded results. The [orchestrator README](../orchestrator/README.md) documents the additional workers and agreement semantics.
