# Shared matching and evaluation tools

The current pipeline uses a frozen neural relevance model and source-cited pair reviews. Both architectures share the scorer and evaluation rules. The target is nDCG@5 >= **0.80** for each, with an orchestrator advantage to be tested. Neither target is a guaranteed result.

| File | Purpose |
|---|---|
| [`reranker.py`](reranker.py) | Pinned Qwen3-Reranker-0.6B, lazy loading, complete pair coverage, long-input windows and neural accounting. |
| [`assessment.py`](assessment.py), [`review.txt`](review.txt) | Shared fit rubric, source citations, neutral unknowns and deterministic score fusion. |
| [`common.py`](common.py) | Input/output validation, worker-specific models, HTTP calls, retries and accounting. |
| [`rjdfit_eval.py`](rjdfit_eval.py) | Pools, paired evaluation, development-only tuning, confidence intervals and target reports. |
| [`presort.py`](presort.py), [`rank.txt`](rank.txt) | The historical BM25 and listwise ranking controls. |

## Configurations

| Config | Reviewer model | Pipeline |
|---|---|---|
| `reranker_resume_query_experiment.json` | Qwen3 4B instruct | Resume-query candidate from exploratory development replay; no cutoff audits |
| `reranker_4b_experiment.json` | Qwen3 4B instruct, q4_K_M | Shared 0.6B neural reranker; one overall reviewer versus three specialized reviewers |
| `reranker_14b_experiment.json` | Qwen3 14B, q4_K_M, thinking off | Same reranker and architecture comparison with larger reviewers |
| `accuracy_4b_experiment.json`, `accuracy_14b_experiment.json` | Corresponding Qwen3 model | Historical BM25 ordering, full resume, three listwise votes versus one-call baseline |
| `local_experiment.json`, `local_14b_experiment.json` | Corresponding Qwen3 model | Original sequential single-ranker orchestrator versus one-call baseline |
| `experiment.json` | GPT-4.1 mini | Original architecture; requires API key and token billing |

The new single-agent mode is a shared-reranker system with one LLM role applied per pair. It is not the historical one-call baseline. The paired experiment measures added extraction, specialized review and dispute handling; it does not attribute the common neural model's gains to orchestration.

Install optional dependencies with `pip install -r requirements-reranker.txt`. Other modes and offline tests do not require PyTorch or Transformers. The neural model downloads to git-ignored `data/model_cache/` and uses a pinned revision. The [official Qwen model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) describes the yes/no pair-scoring protocol. Scores are not calibrated probabilities of hiring fit. Model inference may use CUDA, MPS or CPU (`reranker.device`). Only the newest profiles enable it.

## Development data and frozen evaluation

```sh
pip install datasets
python3 -m shared.rjdfit_eval download
python3 -m shared.rjdfit_eval build --extra-dev 8 --extra-eval 12
```

This preserves the original P01–P30 pools, including all 28 original evaluation resumes, and appends P31–P38 as development-only resumes. It then reserves P39–P50 as 12 prospective evaluation resumes. The resulting workload has 10 dev, 12 prospective eval and the original 28 historical eval resumes. The default `build` without `--extra-dev` retains the original 2/28 split. Keep the seed, base resume count and pool rules fixed when comparing versions. Do not turn previously inspected evaluation resumes into tuning examples.

```sh
python3 -m shared.rjdfit_eval run --config shared/reranker_4b_experiment.json \
  --architectures both --split dev --output results/pair_dev --execute
python3 -m shared.rjdfit_eval summarize results/pair_dev --split dev
python3 -m shared.rjdfit_eval calibrate results/pair_dev --output results/pair_tuned_config.json
python3 -m shared.rjdfit_eval run --config results/pair_tuned_config.json \
  --architectures both --split eval --eval-cohort prospective --output results/pair_eval --execute
python3 -m shared.rjdfit_eval summarize results/pair_eval
```

`calibrate` replays stored predictions and chooses review weights from `[0, 0.1, 0.25, 0.4, 0.6]`, independently for BOTH architectures. Exact ties choose the smallest adjustment. It never changes model predictions or dataset labels. It accepts development-only successful runs, verifies source-input hashes, requires complete scheduled runs and at least five independent development resumes by default, and writes a new resolved config without overwriting the original. `--min-resumes 2` permits an explicitly exploratory two-resume check; it does not establish generalization. Failed runs must remain visible in reported results and be diagnosed before calibration; they cannot be dropped to tune on only the successes.

Weight tuning maximizes development nDCG, not held-out nDCG. The final held-out run must use frozen code, prompts, models and weights. Changing them after observing eval labels requires a new independent test set before making a new generalization claim. Repeated temperature-zero runs can be identical and do not create new independent resumes.

## What the target report establishes

`summarize` and `benchmark` write `target_report.json` with per-architecture mean nDCG, bootstrap intervals by resume, failures, whether the point estimate reaches 0.80, and whether its interval also clears the target. When both systems have matched resume/repetition sets and identical candidate shuffles, the report also gives the paired orchestrator-minus-single difference and bootstrap interval.

It marks an orchestrator advantage as supported only for a prospective evaluation cohort with at least ten distinct resumes and a positive lower bound on the paired interval. Development data never establishes that claim. This is a conservative reporting rule, not proof of broader robustness; dataset labels have uncertain provenance, repeated experimentation affects interpretation, and external workloads are still needed. Reliability is reported separately as failure rates. nDCG is a normalized ranking metric, not classification accuracy or evidence of hiring outcomes.

Failed runs score zero. Unknown or duplicate job IDs receive no credit and retain their original discount position. All attempts count toward latency and known cost. Missing token usage stays unknown rather than becoming zero. Dataset labels are removed before matching. Both systems get every candidate; no label-aware filtering or easier pool is introduced to reach the target.

## Pairwise model comparisons and controls

```sh
python3 -m shared.rjdfit_eval benchmark \
  --configs shared/reranker_4b_experiment.json shared/reranker_14b_experiment.json \
  --architectures both --split dev --repetitions 1 --output results/reviewer_model_dev --execute

python3 -m shared.rjdfit_eval benchmark \
  --configs shared/reranker_4b_experiment.json --architectures both \
  --variants full reranker_only no_adjudication single_ranker serial \
  --split dev --repetitions 1 --output results/pair_ablation_dev --execute
```

| Variant in `evidence_rerank` mode | Change |
|---|---|
| `full` | No override |
| `reranker_only` | Skip all LLM extraction/review and use only neural relevance ordering in both systems |
| `no_adjudication` | Keep three independent reviews but omit the extra dispute audits |
| `single_ranker` | Use one overall reviewer per pair in the orchestrator, retain extraction and omit audits |
| `serial` | At most one orchestrator request at a time |

For historical listwise configs, `no_presort`, `parsed_only`, `single_ranker` and `serial` retain their original meanings. Incompatible controls are rejected rather than silently doing nothing. Server queuing and model caches can affect latency even with identical settings; use repetitions and balanced schedules when assessing cost/speed.

Leave out `--execute` for a dry plan. Every model must be available. Missing or failed models are visible failures, not semantic-quality evidence. The command writes per-experiment `config.json`, `manifest.json`, `runs.jsonl` and `target_report.json`, plus `model_comparison.csv` and a provisional dev-only choice in `selection.json`. No config is selected from `--split eval` results. All-failed configurations are never selected. Comparison intervals retain repeated runs within their resume cluster. The first config/variant is the reference for each architecture, and candidate shuffles must match.

## Fusion and independent review

Every reviewer receives only original source lines, preferences and optional validated extraction. The shared rubric defines good=1, potential=0.5, poor=0, unknown=abstain. The orchestrator needs two positive or two negative assessments to adjust relevance; tied directions preserve the base score. The aggregate includes minority known grades. The single-agent pipeline has one independent assessment. The default fusion weight is 0.25 for both, with percentile-normalized base scores; the raw neural probabilities remain in diagnostics. No scores or verdicts are exposed during reviews or additional dispute audits.

Positive/mismatch findings must cite actual resume and posting lines. Missing degrees, years, location or work authorization are not proven conflicts. Uncited positive/negative claims and verdicts without corresponding findings are normalized to logged unknown assessments; their grades do not affect ranking. Invented source IDs still fail validation. Summaries include corrected-review and abstention rates. Structural validation cannot certify that a cited line semantically supports a judgment. Review quality still needs empirical evaluation. The [orchestrator README](../orchestrator/README.md) details agreement and audit behavior.

## Per-worker models and accounting

`worker_overrides` supports `resume`, `requirements`, `review` (all pair-review workers), exact workers such as `review_evidence`, and the historical `rank`, `rank_skills`, `rank_constraints`, `rank_overall`, and `baseline`. Exact names override their family defaults. For example, add this fragment to a complete local config to evaluate larger reviewers while keeping extraction fixed:

```json
{
  "worker_overrides": {
    "review": {
      "model": "qwen3:14b-q4_K_M",
      "think": false,
      "prices_per_million": {"input": 0, "cached_input": 0, "output": 0}
    }
  }
}
```

A changed model must supply its own prices. `output_limits` overrides merge with base limits. Provider, URL, context, thinking, seed and timeout may be set per worker; use settings supported by that provider. Logs identify the requested worker model, prices, all attempts and neural input tokens. Neural inference is local with zero API charges; hardware/electricity are unmeasured. Cold loading is counted and the backend is reused within a process.

`--resume` requires matching config, workload, prompts, code, architecture schedule and repetition count. The original manifest remains unchanged and prior known costs count toward the resumed budget. Budget checks occur between resumes; in-flight calls can exceed the guard. Every benchmark profile/variant has its own budget, so total spend can scale with the experiment count.

## Tests and recorded evidence

```sh
python3 -m unittest discover -s shared -p 'test_*.py'
```

Offline fake transports check control flow and invariants, not accuracy. The earlier [two-resume voting check](../results_summary/accuracy_dev_2026-11-10/README.md) found no accuracy gain from full-pool voting. The [new two-resume pair-review check](../results_summary/pair_review_dev_2026-11-10/README.md) did not meet the 0.80 target: default live nDCG was 0.302 orchestrated and 0.271 single; equal development calibration produced 0.302 and 0.317. This is not a demonstrated accuracy upgrade. Both experiments remain visible and must not be used to claim a held-out advantage.

The resume-query candidate uses `reranker.query_role: resume` and an explicit career-fit instruction. It improved the best two-resume cached-review replays to 0.434 orchestrated and 0.483 single, still below 0.80; the orchestrator replay selected zero review weight. Compare it on a larger dev cohort before choosing a common scorer for both architectures. The original 28 eval resumes are now historical regression checks; use `--eval-cohort prospective` for newly reserved evaluation data. Historical or mixed cohorts never establish a fresh advantage in the target report.

Compare the input-direction candidate on dev before freezing a common backbone:

```sh
python3 -m shared.rjdfit_eval benchmark \
  --configs shared/reranker_4b_experiment.json shared/reranker_resume_query_experiment.json \
  --architectures both --split dev --repetitions 1 --output results/direction_dev --execute
```

Model selection and calibration remain exploratory until tested on new evaluation resumes. Choose the same scorer profile for the architecture comparison; using different scorers would change the experimental question.
