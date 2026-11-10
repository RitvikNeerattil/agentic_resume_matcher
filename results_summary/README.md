# Evaluation summaries

| Folder | Scope |
|---|---|
| `rjdfit_4b/` | Historical held-out comparison: Qwen3 4B, earlier pipeline/prompts, Colab A100. |
| `rjdfit_14b/` | Historical held-out comparison: Qwen3 14B with parser-limit changes, Colab A100. |
| [`pair_review_dev_2026-11-10/`](pair_review_dev_2026-11-10/README.md) | Current shared-reranker and independent pair-review check: two development resumes, default live scores and equal-grid development replay. The 0.80 target was not met. |
| [`accuracy_dev_2026-11-10/`](accuracy_dev_2026-11-10/README.md) | Feedback revision: two development resumes, three-reviewer versus one-ranker ablation, local 4B model. |

These workloads, pipeline versions and environments differ. The development check is not held-out evidence and does not establish improved accuracy. Manifests preserve configs, prompts and code/workload hashes; raw responses containing dataset text remain outside version control in `results/`.
