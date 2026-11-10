# Data

This folder holds the public dataset and the resume pools built from it. Everything here except this file is git-ignored, so each person downloads and builds their own copy.

```sh
pip install datasets
python3 -m shared.rjdfit_eval download   # data/rjdfit/rjdfit_train.csv and rjdfit_test.csv
python3 -m shared.rjdfit_eval build --extra-dev 8 --extra-eval 12  # 10 dev, 12 prospective eval; original 28 eval pools retained
```

## `data/rjdfit/`

[`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) on Hugging Face: 8,000 rows (6,241 train, 1,759 test) with the columns `resume_text`, `job_description_text` and `label` (No Fit, Potential Fit or Good Fit). The rows repeat a few hundred unique resumes and job descriptions, so each resume appears with many jobs. The dataset page has no card, so the license and the way the labels were made are unknown.

## `data/rjdfit_workload/pools.jsonl`

One line per resume, built by `shared.rjdfit_eval build` (seed 585, 30 base resumes by default; `--extra-dev 8 --extra-eval 12` appends eight dev and twelve prospective eval resumes):

| field | notes |
|---|---|
| `resume_id` | Original P01–P30; added dev P31–P38; prospective eval P39–P50 with the suggested flags |
| `split` | P01/P02 and P31–P38 are dev; original P03–P30 and new P39–P50 are eval |
| `evaluation_cohort` | `prospective` for newly reserved eval resumes; absent on original pools, interpreted as historical |
| `resume` | Resume text, flattened and split into short lines |
| `pool` | The resume's candidate jobs, each with `job_id` (`D001`...), `description` and the dataset's `label` |

Build rules: at least 8 labeled jobs and at least 2 Potential or Good Fit per resume, up to 20 jobs per pool, and rows whose duplicates disagree on the label are dropped. Change them with `--resumes`, `--min-pool`, `--max-pool` and `--min-relevant`. The build prints pool sizes, the relevant share and the median number of resume lines.

## Matching and tuning boundaries

Dataset labels stay in the evaluator and are removed before either matcher is called. The current dedicated reranker scores every resume–job pair, and pair reviews see only the original source text, preferences and optional validated extraction. Neural scores, peer conclusions and labels are withheld from reviewers. Historical BM25 ordering also retains every job. Tune prompts and choose models on the dev split, then freeze settings for evaluation. Without `--extra-dev`, only two dev resumes are available, so model selection is exploratory. Appending dev resumes preserves the original held-out pools; do not relabel inspected evaluation resumes as development data. Calibration records source hashes, and evaluation rejects overlap with those calibration resumes.

## `data/model_cache/`

Git-ignored Hugging Face snapshots for the pinned Qwen3 reranker. The first live neural scoring call downloads the configured revision; subsequent runs reuse the cache. No model weights are committed. Dependencies are listed in [`requirements-reranker.txt`](../requirements-reranker.txt). For air-gapped use, download the snapshot first and set `reranker.local_files_only: true` (or `HF_HUB_OFFLINE=1`).

## Older workload

The original hand-labeled workload (50 Greenhouse and Lever postings, 10 anonymized student resumes, 400 team labels, and the first benchmark reports) was removed from the repository. It is still in git history, and its results are summarized in the main README.

The original 28 eval resumes have already been analyzed. Keep them as regression checks and use newly reserved P39–P50 for a fresh test after freezing settings: `run --split eval --eval-cohort prospective ...`. Do not inspect these new labels, model results or examples during tuning.
