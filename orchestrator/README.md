# Orchestrated resume-to-job matching

The new `evidence_rerank` pipeline combines a frozen semantic pair scorer with independent skills, requirements and evidence reviews. It aims for nDCG@5 of at least **0.80**, with a measured improvement over an equally equipped single-agent pipeline. These are evaluation targets, not established results. The earlier voting experiment did not improve development accuracy; its results remain in the [main README](../README.md).

| Component | Purpose |
|---|---|
| [`review.py`](review.py) | Parallel extraction, blind pair reviews, bounded dispute audits and final fusion. |
| [`../shared/reranker.py`](../shared/reranker.py) | Pinned Qwen3-Reranker-0.6B inference, complete candidate scoring and token accounting. |
| [`../shared/assessment.py`](../shared/assessment.py) | Source-ID validation, reviewer agreement, score normalization and fusion. |
| [`prompts/review_skills.txt`](prompts/review_skills.txt) | Demonstrated skills, tasks and transferable experience. |
| [`prompts/review_requirements.txt`](prompts/review_requirements.txt) | Mandatory requirements, seniority, explicit conflicts and unknowns. |
| [`prompts/review_evidence.txt`](prompts/review_evidence.txt) | Independent audit of whether original sources support a match. |
| [`prompts/review_adjudicator.txt`](prompts/review_adjudicator.txt) | Independent source audit for disputed pairs near the top-five boundary. |
| [`workflow.py`](workflow.py), [`validation.py`](validation.py) | Extraction, evidence checks and routing to the current or historical pipeline. |
| [`consensus.py`](consensus.py) | Bounded concurrency and the historical listwise voting implementation. |

## Web application integration

The [Shortlist frontend](../web/README.md) exposes this pipeline as **Specialist review team**. A [FastAPI API and RQ worker](../api/README.md) receive extracted resume text, preferences and 5–30 user-supplied or configured job postings, then call `orchestrator.match` in live mode. Results preserve the top-five contract and project validated review findings into explanations, supporting quotes and information to investigate. Model diagnostics and full resumes are not returned wholesale. Demo mode uses a separately labeled text-overlap implementation and does not invoke reviewers. The application does not change measured research results. See [Docker and Vercel setup](../deploy/README.md).

## Current pipeline

1. **Score every pair.** Qwen3-Reranker-0.6B receives the posting as the requirements query and the resume as the candidate document, with an instruction tailored to job matching. The model revision is pinned. Dataset labels are excluded. All jobs survive. Very long source pairs use overlapping windows with explicitly logged max pooling; exceeding the window budget fails visibly instead of silently truncating text. The score is a relevance signal, not a calibrated probability of hiring fit.
2. **Extract in parallel.** Alongside reranking, the existing resume parser and batched requirement extractor select validated original source lines. Reviewers retain access to the full resume and posting, so extraction omissions do not erase evidence.
3. **Review independently.** Each job receives three separate source-based assessments: skills/task fit, mandatory requirements, and evidence support. No reviewer receives relevance scores, ranks, other candidates, dataset labels or peer opinions. Each outputs `good`, `potential`, `poor` or `unknown`, up to four findings, and a short explanation. Findings cite local resume and job line IDs. Supported and contradicted findings require both sources; missing evidence is unknown. The controller restores exact source quotes. Uncited claims and grades without corresponding evidence are normalized to unknown and logged; their grades cannot change ranking. Invalid source IDs still fail validation. Citation validity establishes source existence, not semantic correctness.
4. **Require agreement for adjustments.** Good and potential are positive votes; poor is a negative vote; unknown abstains. At least two reviewers must agree on direction, and tied directions cause no adjustment. The mean grade includes all non-abstaining reviewers, including a minority view. Grades are good=1, potential=0.5, poor=0. Agreement changes an individual pair's score; reviewers never have to converge on the same five jobs. Unknowns and unresolved disagreements preserve the semantic ordering.
5. **Audit disputes selectively.** At most two disputed pairs closest to the preliminary fifth-place score receive another independent source review. The audit also sees no earlier judgments or scores. This can add evidence without circulating peer answers. There is no repeated reconciliation loop.
6. **Combine and rank.** Convert semantic scores to within-pool percentiles, using average ranks for ties. For a pair with an agreed review signal, `final = (1 - review_weight) * semantic_percentile + review_weight * mean_review_grade`. Otherwise retain the semantic percentile. The default review weight is 0.25. Sort descending and break ties by job ID. Return five distinct valid IDs, disclose differing assessments in explanations, and preserve all source reviews and scores in diagnostics.

The same model can make correlated mistakes across reviewer roles. No output is claimed accurate merely because reviewers agree. The new design must beat its single-reviewer and reranker-only controls on held-out data before it supports stronger accuracy claims. Robustness also requires separate failure and perturbation checks; nDCG alone does not establish it.

## Fair single-agent comparison

The new [single-agent pair-review pipeline](../single_agent/README.md) receives the same complete pool, original sources, frozen reranker, core review rubric, grade mapping, normalization and default fusion weight. It uses one overall reviewer per pair and no extraction workers or dispute audits. Both systems can tune their fusion weight over the same development-only grid. The paired comparison measures the added value of specialized review.

This changes the baseline from a one-call listwise matcher to a shared-reranker system with one LLM reviewer role. Historical one-call results must be labeled separately. The old one-call mode remains available.

## Configure and run

Install optional inference dependencies and ensure the configured reviewer model is available in Ollama:

```sh
pip install -r requirements-reranker.txt
python3 -m shared.rjdfit_eval run --config shared/reranker_4b_experiment.json \
  --architectures both --split dev --output results/pair_dev --execute
python3 -m shared.rjdfit_eval summarize results/pair_dev --split dev
```

The first live use downloads the pinned public reranker into git-ignored `data/model_cache/`. Its model card and inference protocol are [documented by Qwen](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B). Optional PyTorch/Transformers imports occur only in this mode, so the original matchers and offline tests still work with the standard library.

[`reranker_4b_experiment.json`](../shared/reranker_4b_experiment.json) and [`reranker_14b_experiment.json`](../shared/reranker_14b_experiment.json) share the same 0.6B reranker and differ in the LLM reviewer model. The 14B model must be installed separately; larger reviewers are not assumed to be more accurate.

```json
{
  "orchestrator": {
    "mode": "evidence_rerank",
    "max_workers": 3,
    "agreement_votes": 2,
    "max_adjudications": 2
  },
  "single_agent": {"mode": "evidence_rerank", "max_workers": 3},
  "fusion": {"review_weight": 0.25, "score_normalization": "percentile"},
  "evaluation": {"target_ndcg5": 0.8}
}
```

For N jobs the orchestrator normally uses one neural scoring operation, two extraction calls, 3N review calls and up to two dispute-audit calls; the single-agent pipeline uses one scoring operation and N review calls. Each LLM call permits one logged retry. Calls are bounded by `max_workers` (1–3); the server can still queue them. All scheduled calls finish before an error returns, retaining their usage and cost. Reused validated `requirements=` saves one extraction call. A missing reranker, invalid citations or exhausted retries fail the run; the evaluator scores it zero. There is no silent switch to a weaker backend.

`client.diagnostics` includes raw and normalized pair scores, source-cited reviews, dispute selection and final fusion. `client.calls` records neural input tokens and all LLM attempts. Local neural inference has zero API charges; hardware and electricity are unmeasured. Cold model-loading time is included, and later runs can reuse the loaded model.

## Development tuning and target checks

See [shared/README.md](../shared/README.md) for additional development resumes that preserve the original held-out set, development-only fusion calibration, controls and `target_report.json`. Aim for 0.80 on both systems, then assess the paired difference. The report never declares an orchestrator advantage from development data or from a requested target.

```sh
python3 -m unittest discover -s shared -p 'test_*.py'
```

Offline tests check mechanics, not ranking accuracy: actual concurrency, source grounding, blind reviewer inputs, complete candidate coverage, neutral unknowns, bounded audits, failure accounting, fair shared-model inputs, calibration leakage protection and metric correctness.

## Historical modes

Configs without `mode: evidence_rerank` retain the earlier behavior. `accuracy_4b_experiment.json` and `accuracy_14b_experiment.json` use lossless BM25 ordering, parallel extraction, three full-pool top-five ballots and at most one peer-visible reconciliation round. `experiment.json`, `local_experiment.json` and `local_14b_experiment.json` explicitly use the older sequential, single-ranker architecture. These controls remain available, with their exact prompts and code recorded in each run manifest.

The separate [`reranker_resume_query_experiment.json`](../shared/reranker_resume_query_experiment.json) candidate swaps scorer input direction and uses a career-fit instruction; reviewer inputs stay unchanged. Its best two-resume development replays were 0.434 orchestrated and 0.483 single, with no measured benefit from specialized reviews. It needs prospective validation. Newly reserved eval resumes are selected with `--eval-cohort prospective`; the original 28 are regression checks after prior analysis.
