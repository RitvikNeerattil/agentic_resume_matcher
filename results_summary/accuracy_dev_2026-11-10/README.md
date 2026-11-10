# Feedback revision: development check, November 10, 2026

Two existing rjdfit development resumes (20 and 9 jobs), one run each per variant, Qwen3 4B instruct q4_K_M through local Ollama, temperature 0. Both variants use BM25 ordering, the full resume, revised prompts and bounded parallel extraction. Only the ranking stage changes: three role-specific reviewers with majority support versus one ranker using the shared rubric. Both three-reviewer runs needed the second voting round. All four runs succeeded without per-call retries.

| Variant | Mean nDCG@5 | Precision@5 | Median seconds | Median tokens | Failures |
|---|---:|---:|---:|---:|---:|
| Three reviewers | 0.404 | 0.400 | 145.5 | 105,070 | 0/2 |
| One ranker | 0.455 | 0.500 | 75.2 | 28,662.5 | 0/2 |

The single-ranker minus three-reviewer paired nDCG difference is +0.051; the bootstrap interval over these two resumes is [0.000, 0.102]. This small development check does not establish a significant improvement or justify general conclusions. It does not isolate presorting, full-resume context, or the shared prompt changes. The provisional development selection chooses the one-ranker variant; the agreement feature remains available for evaluation.

The local server's concurrency was not changed for this check; timing can include request queueing and cache reuse. These local latencies should not be compared directly with historical Colab A100 numbers. API token charges are $0; hardware and electricity are unmeasured. The 14B model was not installed locally, so no new 4B/14B model comparison was run. No held-out evaluation was run for this revision.

`model_comparison.csv`, `per_resume.csv`, exported configs, exact prompts and code/workload hashes are included. Raw outputs, explanations, resume text and job descriptions remain in the git-ignored `results/accuracy_dev_20261110/` folder. The comparison is reproducible with:

```sh
python3 -m shared.rjdfit_eval benchmark \
  --configs shared/accuracy_4b_experiment.json --variants full single_ranker \
  --split dev --repetitions 1 --output results/accuracy_dev_rerun --execute
```

Tune/select on development data, freeze settings, and use a new output directory for held-out evaluation. See the [shared evaluation instructions](../../shared/README.md) for matched model comparisons and the remaining ablations.
