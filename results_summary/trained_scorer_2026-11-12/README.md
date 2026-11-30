# Trained history scorer: scorer-only and dev full-pipeline results (November 12, 2026)

This is the first component in the project that is **fitted to rjdfit labels**. It replaces the frozen Qwen3 reranker as the shared pair scorer when a config sets `reranker.backend` to `trained` (`shared/trained_scorer_experiment.json`). Unless a section says otherwise, numbers are the scorer alone, with LLM reviews disabled (`--variants reranker_only`). Both architectures produce identical rankings in those runs; only the dev full-pipeline section below compares single with orchestrated.

## What it learns

Two small logistic models (relevant, good) over seven features: TF-IDF cosine between resume and posting, how often other training resumes were labeled a fit for the same posting, and that history restricted to the ten most similar training resumes. The ranking score is expected label gain.

rjdfit has 351 distinct postings across 8,000 rows, and every posting in the evaluation pools also appears with training resumes. Ranking postings only by how often other resumes were labeled a fit for them, without reading the resume, already scores about 0.76 to 0.82 nDCG@5 on these pools. **Most of the gain over the earlier pipelines comes from this posting-level label regularity, not from better resume understanding.** For a posting that never appeared in training, including every posting in the web application, the history features are empty and the scorer reduces to text similarity (about 0.54 in cross-validation).

## Results

Training used 593 resumes and 6,977 consistently labeled pairs. The 50 resumes in the dev and eval pools were excluded, and a resume found in the training table is never allowed to read its own labels.

| Data | Resumes | nDCG@5 | 95% bootstrap interval |
|---|---:|---:|---|
| Resume-grouped 5-fold cross-validation on training resumes | 250 | 0.785 | 0.754 to 0.813 |
| Dev pools | 10 | 0.816 | 0.738 to 0.896 |
| Original eval pools | 28 | 0.780 | 0.706 to 0.850 |
| Prospective eval pools | 12 | 0.751 | 0.593 to 0.897 |

For comparison on the original 28 eval resumes: random ordering about 0.46, BM25 presort 0.554, best frozen LLM pipeline 0.568.

The 0.80 target is not established. The point estimate is at or just below it and every interval includes values under 0.80.

## Full pipelines with LLM reviews (dev only)

Both pipelines were run once on the 10 dev pools with this scorer and Qwen3 4B reviews (`qwen3:4b-instruct-2507-q4_K_M`, review weight 0.25, percentile normalization). All 20 runs completed.

| Dev, 10 resumes | nDCG@5 | 95% bootstrap interval | Precision@5 | Top-1 relevant | Median time | Median tokens |
|---|---:|---|---:|---:|---:|---:|
| Scorer alone, no LLM | 0.816 | 0.738 to 0.896 | | | under 1s | 0 |
| Orchestrated with reviews | 0.793 | 0.730 to 0.860 | 0.70 | 0.80 | 2,571s | 260,040 |
| Single agent with reviews | 0.772 | 0.672 to 0.866 | 0.70 | 0.70 | 593s | 53,391 |

- **Reviews did not help.** Against the scorer alone, orchestrated tied on 7 resumes and was lower on 3; single tied on 4, was higher on 2 and lower on 4.
- **No orchestrator advantage is established.** Paired orchestrated minus single was +0.021 (interval -0.026 to +0.083): better on 2 resumes, worse on 3, tied on 5. Most of the mean difference is one resume (P33, +0.268). Orchestrated took about 4.3 times the time and 4.9 times the tokens.
- **Calibration turned the reviews off.** Replaying the saved reviews over review weights 0, 0.1, 0.25, 0.4 and 0.6 gave the best dev score at 0 and 0.1 for both architectures (0.816, the scorer's own ranking). `calibrate` selected 0.0.
- **Reviewers often abstained.** 77 of 150 single assessments and 283 of 470 orchestrated assessments were corrected to unknown.

These are development results on 10 resumes. No eval run was made with reviews, because the dev-selected setting (weight 0) is the scorer-only ranking already reported above. Times come from a 6 GB laptop GPU that could not hold the model at the configured 40,960-token context and was also serving the deployed stack; they are not comparable to the Colab timings.

Files: `dev_full_comparison.csv`, `dev_full_paired_resumes.csv`, `dev_full_target_report.json`, `dev_full_review_weight_calibration.json`.

## Caveats

- Feature and model choices were made with cross-validation on training resumes only. However, an exploratory probe before this design scored several simple rankers on all three pool sets, so the prospective cohort is no longer uninspected.
- Posting identity is matched by normalized text. Near-duplicate resumes across training and evaluation rows were not checked.
- The label origin of rjdfit is still unknown.

## Reproduce

```sh
python3 -m shared.rjdfit_eval build --extra-dev 8 --extra-eval 12
python3 -m shared.rjdfit_eval train-scorer
python3 -m shared.rjdfit_eval benchmark --configs shared/trained_scorer_experiment.json \
  --architectures both --variants reranker_only --split eval --eval-cohort historical \
  --repetitions 1 --output results/trained_scorer_only_eval_historical --execute
```

Dev full pipelines and calibration (several hours on a 6 GB GPU):

```sh
python3 -m shared.rjdfit_eval run --config shared/trained_scorer_experiment.json   --architectures both --split dev --output results/trained_full_dev --execute
python3 -m shared.rjdfit_eval summarize results/trained_full_dev --split dev
python3 -m shared.rjdfit_eval calibrate results/trained_full_dev --output results/trained_tuned_config.json
```

Training and scoring use only the Python standard library. The fitted artifact (`data/scorer/model.json`) holds bag-of-words vectors derived from dataset resumes and is git-ignored. `scorer_training.json` here records its training metadata and fitted weights without source text.
