# Neural reranker and independent reviews: development check

Two existing rjdfit development resumes (20 and 9 jobs), one live run per architecture, temperature 0. Both systems used the pinned Qwen3-Reranker-0.6B model and local Qwen3 4B instruct reviewers. The query was the job posting, the document was the resume, and the review weight was 0.25 with percentile-normalized semantic scores.

The single-agent system used one overall reviewer per pair. The orchestrator added validated extraction, three separate source reviewers per pair, directional agreement and up to two blind dispute audits near the fifth-place boundary. All four final runs succeeded without request retries. Unsupported claims with missing citations were converted into logged unknown assessments rather than affecting scores.

| Architecture | Mean nDCG@5 | Precision@5 | Median seconds | Median tokens | Failed runs | Corrected/unknown assessments |
|---|---:|---:|---:|---:|---:|---:|
| Orchestrated | 0.302 | 0.400 | 308.5 | 203,987.5 | 0/2 | 48/91 (52.7%) |
| Single reviewer | 0.271 | 0.300 | 67.6 | 55,930 | 0/2 | 13/29 (44.8%) |

Both systems scored zero nDCG on P02. The default paired orchestrator-minus-single difference was +0.031, with a two-resume bootstrap interval [0.000, 0.063]. This establishes neither superiority nor robustness, and neither system met the 0.80 target.

## Equal development calibration

The same review-weight grid `[0, 0.1, 0.25, 0.4, 0.6]` was replayed independently for both architectures using the stored model predictions. This was an explicitly exploratory `--min-resumes 2` calibration; the normal minimum is five independent development resumes.

| Architecture | Selected weight | Best development replay nDCG@5 |
|---|---:|---:|
| Orchestrated | 0.25 | 0.302 |
| Single reviewer | 0.60 | 0.317 |

These are training/development replay scores, not new live inference or held-out results. The calibrated paired difference was -0.015, interval [-0.107, +0.077]. The single-agent best replay was higher, so the small default-setting orchestrator lead must not be used to claim the orchestrator is more accurate. The previous full-pool single-ranker control scored 0.455 on the same two development resumes; this new approach has not demonstrated an overall accuracy improvement.

High abstention/correction rates show that many model judgments failed the evidence rules. Existing citations establish source membership, not whether a claim is semantically justified. Earlier strict-validation development attempts are retained locally in `results/pair_review_dev_20261110/` and `results/pair_review_dev_20261110_v2/`; those checks exposed unsupported conflicts and were not mixed with this finalized pipeline's measurements.

No held-out run or new 14B reviewer comparison was performed. Local timing includes queuing and model-cache effects and should not be compared directly with the historical Colab A100 results. API token charges are zero; hardware/electricity costs are unmeasured.

## Files and reproduction

- `comparison.csv`, `per_resume.csv`, `paired_resumes.csv`: final live runs.
- `config.json`, `manifest.json`: exact live configuration, prompts and source/workload hashes.
- `target_report.json`: target and paired-comparison checks for the live runs.
- `calibration_grid.csv`, `tuned_exploratory_config.json`, `calibrated_replay_per_resume.csv`, `target_report_calibrated_replay.json`: explicitly exploratory replay and its provenance.

Raw responses and source quotes remain in git-ignored `results/pair_review_dev_20261110_final/`. No raw dataset text or generated explanations are exported here.

```sh
python3 -m shared.rjdfit_eval run --config shared/reranker_4b_experiment.json \
  --architectures both --split dev --output results/pair_dev_rerun --execute
python3 -m shared.rjdfit_eval summarize results/pair_dev_rerun --split dev
```

The live command above assumes the original two-dev workload (`build` without extra flags); extra dev resumes change the run size. For a larger, prospective development/evaluation workflow, use the [shared instructions](../../shared/README.md). Append new dev resumes while preserving the original eval set, tune both systems equally, freeze settings, and then evaluate. Do not select models or weights from held-out labels.

## Scorer input-direction and instruction experiment

A subsequent bounded development check compared three task instructions and input directions, reusing the committed independent reviewer assessments. No reviewer had seen a scorer output. Cutoff-specific additional audits were omitted for every variant, since changing the scorer changes which jobs would be audited. This is a counterfactual development replay, not a fresh full-pipeline run.

| Scorer variant | Best orchestrated replay | Best single-agent replay |
|---|---:|---:|
| Resume query, career-fit instruction | 0.434 | 0.483 |
| Job query, transferable-experience instruction | 0.278 | 0.317 |
| Resume query, general-relevance instruction | 0.329 | 0.398 |

The career-fit resume-query variant was best for both systems in this small check. Its best review weights were 0.0 for the orchestrator and 0.6 for the single-agent pipeline: specialized review did not improve the semantic ordering in this replay. **The 0.80 target and orchestrator-superiority hypothesis remain unmet.** Scores selected after several development checks on two resumes are especially vulnerable to overfitting.

The implemented `query_role: resume` option was then independently run on all 29 development pairs and exactly reproduced the pilot scorer probabilities. This verifies the scorer implementation, not the cached-review replay's generalization. `resume_query_replay.json` contains the fresh semantic scores, runtime metadata and replay grid without source text. `scorer_instruction_grid.csv` retains all three tested variants. `tuned_resume_query_exploratory_config.json` records the best replay weights and source provenance; it is not a validated production configuration.

[`shared/reranker_resume_query_experiment.json`](../../shared/reranker_resume_query_experiment.json) exposes this next candidate with a common default review weight of 0.25 and no cutoff audits, so it can be evaluated prospectively. Choose a common scorer configuration for both systems before making an architecture comparison. Recalibrate on a larger development set, then freeze settings and evaluate newly reserved resumes. The original 28 evaluation resumes have already been analyzed and serve as regression checks.
