# One Agent or Many?

**Orchestrated vs. Single-Agent Resume-to-Job Matching**  
CSCE 585: Machine Learning Systems | Fall 2026

**Final presentation video:** [One Agent or Many? Single vs. Multi-Agent LLMs for Resume-to-Job Matching](https://youtu.be/4G4pw5hmdJk)

This project compares a single LLM reviewer role with a workflow of specialized reviewers for resume-to-job matching. The current experiment equips both with the same frozen neural reranker; the original one-call baseline remains available as a separate control. We measure whether splitting up the work improves recommendations enough to justify the extra latency and token cost. Neither approach is trained or fine-tuned. Both use frozen models; prompt revisions and model selection are evaluated separately from training.

**Current implementation:** The new `reranker_*` profiles score every resume–job pair with pinned Qwen3-Reranker-0.6B, then compare one overall reviewer with independent skills, requirements and evidence reviewers. Reviewers cannot see relevance scores or peer conclusions. Source-cited findings, neutral unknowns, bounded blind dispute audits and development-only fusion tuning replace full-pool voting. The goal is **nDCG@5 >= 0.80 for both pipelines**, with a positive paired orchestrator improvement. These are targets; no new held-out accuracy claim is established.

**Historical benchmark:** Both matchers are implemented, tested offline and evaluated on the public [rjdfit dataset](#deviation-from-the-original-proposal) (28 held-out resumes, Qwen3 4B and Qwen3 14B on a Colab A100). Single-agent scored higher on nDCG@5 at both model sizes, but the gap is within noise, and multi-agent costs about 4x the time and 3x the tokens. See [Results on rjdfit](#results-on-rjdfit). The latest progress slides are in `progress_update_2026-10.pptx`.

## Resume matching web app

The repository now includes **Shortlist**, a Next.js + shadcn/ui frontend with PDF/DOCX/TXT resume upload, optional preferences, five ranked jobs, source-grounded review findings in live mode, side-by-side comparison, export and deletion. A FastAPI API, private Redis queue and separate RQ worker connect it to both existing pipelines without keeping an HTTP request open during inference.

**Browser (Docker):**

```sh
python3 scripts/setup_app.py
docker compose up --build
```

Open `http://localhost:3000`. Setup preserves existing `.env` credentials. The default **demo mode** uses text overlap and clearly labeled fictional roles, so the interface works without model downloads. Enable live models and upload real job postings to use the existing matching system; the app does not search job boards or use research evaluation pools as a live catalog. Application rankings are not hiring probabilities and do not establish new benchmark results.

**Desktop app (Electron):** the same frontend runs as a Windows desktop app from [`desktop/`](desktop/). Start the API with its port published, then launch the app (Node 20.9 or newer):

```sh
python3 scripts/setup_app.py
docker compose -f compose.yaml -f compose.dev.yaml up --build -d redis api worker
cd desktop
npm ci
npm run dev
```

On first launch, enter the API URL (default `http://127.0.0.1:8000`) and the `API_SECRET` from `.env`, then choose **Test connection** and **Save**. The secret is encrypted with the operating system's secure storage and is passed only to the app's embedded server, never to the page. `npm run dist` on Windows builds an installer. See the [desktop README](desktop/README.md).

See the [frontend README](web/README.md), [API and catalog format](api/README.md), and [Docker/live inference/Vercel deployment guide](deploy/README.md). Docker packages the complete local stack. Vercel configuration covers the frontend and an optional container API/worker-daemon template with managed Redis; deployment has not been performed.

**Vercel setup:** import the frontend with **Root Directory `web`**, Node 24 and native Next.js output. Set the server-only HTTPS `MATCH_API_URL` and shared `API_SECRET` in the intended deployment environments. The repo includes region/timeout settings, protected-backend support, adaptive polling, deployment exclusions and CI checks. The optional worker image caches its pinned reranker for offline startup; its 4 GiB Vercel daemon template requires an eligible plan. [Exact settings and deployment steps](deploy/README.md#vercel).

## Accuracy target and claim criteria

| Aim | How it is checked |
|---|---|
| nDCG@5 >= 0.80 for the orchestrator and single-agent pipeline | `target_report.json` reports each measured mean, its bootstrap interval, and whether the point estimate and interval clear 0.80. |
| Higher orchestrator ranking quality | Compare the same resumes, full pools, reranker and reviewer base model. The report supports an advantage only on a newly reserved prospective eval cohort with at least ten distinct resumes and a positive lower bound on the paired nDCG difference. |
| More robust matching | Report failures, unknown/abstaining reviews, corrected unsupported assessments and behavior under source/order perturbations. A higher nDCG score alone does not establish robustness. |

nDCG is normalized ranking quality, not classification accuracy or a probability that a recommendation is suitable. Both systems get the same candidates and the same development weight-search grid. Model choice, prompts and weights are selected on dev data, then frozen for evaluation. Results determine whether the claims hold. The earlier voting experiment scored lower than its single-ranker control; those measurements remain below.

## Deviation from the original proposal

The original plan used 50 job postings (Greenhouse and Lever) and 10 student resumes, with 400 resume-job pairs labeled by the three of us. We replaced that workload with the public [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) dataset ("rjdfit") because it already has labels, which removes the biggest threat to the evaluation (our own judgments) and gives us far more resumes.

What changed:

| | Original proposal | Now |
|---|---|---|
| Resumes | 10 anonymized student resumes (8 evaluated) | Original: 30 resumes (2 dev, 28 eval). New options append 8 dev and 12 prospective eval resumes while preserving the original 28 as regression pools. |
| Jobs | 50 postings we collected, 20 or 50 per run | Each resume's own labeled jobs from rjdfit, 8 to 20 per resume |
| Labels | 400 pairs labeled by the team | rjdfit's labels: No Fit, Potential Fit, Good Fit |
| Main metric | Precision@5 | nDCG@5 (also precision@5, top-1 hit rate, and a random baseline) |
| Workload size (RQ3) | 20 vs 50 jobs | Small, medium and large pools (<=12, 13-16, >16 jobs) |
| Reuse ablation | 6 runs reusing extracted job requirements | Not part of the new evaluation |

At the dataset switch, the matchers, prompts, model, output contract and cost accounting were unchanged. The later feedback-driven revision below changes prompts and the orchestrated architecture; it needs a fresh evaluation.

Things to keep in mind when reading rjdfit results:

- The dataset page has no card, so we cannot tell how the labels were produced (people, rules or an LLM). We should not call them "human labels" in the report unless we confirm that.
- The text is messy PDF-style text. The resumes cover many fields (IT, data, sales and more), and many postings are recruiter emails, not clean job ads. `shared/rjdfit_eval.py` splits the text into short lines so the orchestrator's evidence selection works.
- About 58% of the jobs in our pools are Potential or Good Fit, so choosing five jobs at random already gets precision@5 near 0.6. nDCG@5 (which also rewards ranking Good above Potential) is the main number, and the summary prints the random baseline next to precision.

## Results on rjdfit

**Historical listwise pipelines.** 28 held-out resumes (pools of 8 to 20 jobs), one run per resume per architecture, temperature 0, Colab A100. Failed runs would score 0. nDCG@5 is the main metric; random Precision@5 is 0.583. Summary files are in [`results_summary/`](results_summary/) (raw model responses stay on Drive because they contain dataset text).

| Model | Architecture | nDCG@5 | Precision@5 | Top-1 hit | Failed runs | Median time | Median tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3 4B | Single | 0.568 | 0.679 | 0.643 | 0 of 28 | 5.5s | 9.9k |
| Qwen3 4B | Orchestrated | 0.512 | 0.629 | 0.607 | 2 of 28 | 20.9s | 32.2k |
| Qwen3 14B (q4_K_M) | Single | 0.533 | 0.700 | 0.714 | 0 of 28 | 10.6s | 9.9k |
| Qwen3 14B (q4_K_M) | Orchestrated | 0.486 | 0.664 | 0.429 | 0 of 28 | 40.8s | 32.0k |

What the numbers say:

- **No evidence that splitting the work helps.** On the 14B run, single was better on 15 resumes, orchestrated on 12 and 1 tied. The mean nDCG@5 gap is -0.047 (bootstrap 95% interval about -0.14 to +0.02). On the 4B run it was -0.056, and the two failed runs (below) were the whole gap.
- **A bigger model did not raise nDCG@5.** Both architectures dropped about 0.03 from 4B to 14B; Precision@5 rose slightly. Precision@5 is only modestly above the 0.58 random-precision baseline.
- **Cost.** Orchestrated used about 3.9x the time and 3.2x the tokens at both sizes. The 14B eval took about 24 minutes of model time (4.7 single, 19.1 orchestrated) versus about 14 for 4B.
- **One resume drives much of the 14B gap.** On P06 (a software-engineering resume) the orchestrated ranker said the resume "highlights skills in accounting" and picked five accounting jobs (nDCG@5 0.00; single got 0.97). Its resume parser had correctly listed C#, ASP.NET and SQL, so the error is in the ranking step. Without P06 the mean gap is about -0.01.
- **Pool size (14B, hints only, 9 / 7 / 12 resumes):** orchestrated is behind on pools of 12 or fewer jobs (0.41 vs 0.56) and level on larger pools (13-16: 0.54 vs 0.52; over 16: 0.51 vs 0.52). See `results_summary/rjdfit_14b/by_pool_size.csv`.

Why the 4B orchestrated runs failed: on P03 and P17 the resume parser listed about 60 skills and hit its 2,000-token output cap, twice. The fix (in `shared/local_14b_experiment.json` and `orchestrator/prompts/resume.txt`) raises the cap to 4,000 tokens and asks for at most 15 skills. The 4B numbers above were produced before that fix; the 14B run used it and had no failures. Because the parser limits and the model both changed between the two runs, 4B versus 14B is not a clean model-size comparison.

Caveats for these historical results: one run per resume (no run-to-run variance), labels of unknown origin, and the orchestrated ranker saw parsed facts rather than the full resume. The new accuracy profiles supply the full resume, but that change is not reflected in this table.

### Shared reranker with independent reviews: development check

The new pair-review pipeline was tested on the same two existing development resumes with Qwen3 4B reviewers and a shared frozen Qwen3-Reranker-0.6B. All four final runs completed successfully. This is experimental integration, not a demonstrated accuracy upgrade.

| Architecture | Default-weight live nDCG@5 | Best equal-grid dev replay | Corrected/unknown reviews | Median live time |
|---|---:|---:|---:|---:|
| Orchestrator | 0.302 | 0.302 | 48/91 | 308.5s |
| Single reviewer | 0.271 | 0.317 | 13/29 | 67.6s |

Both systems scored zero on the second resume. The 0.80 target was not met. After tuning both on the same weight grid, the single-agent replay was higher. Two development resumes cannot establish superiority or robustness, and the new approach has not beaten the earlier single-ranker control on this workload. Calibration reuses predictions; its scores are not held-out results. A separate resume-query instruction experiment improved the best cached-review replays to **0.434 orchestrated / 0.483 single**, still below target and favoring single-agent matching; the best orchestrator weight was zero, so reviews added no measured benefit in that replay. [Detailed results, configs, source hashes and target reports](results_summary/pair_review_dev_2026-11-10/README.md) preserve the measurements without raw dataset text.

### Feedback revision: development check (November 10, 2026)

A new local Qwen3 4B run compared the three-reviewer profile with its single-ranker ablation on the same two development resumes. Both variants used BM25 ordering, full-resume context and the revised shared rubric. This is not a comparison with the one-call baseline or the historical pipeline.

| Variant | nDCG@5 | Precision@5 | Failures | Median time | Median tokens |
|---|---:|---:|---:|---:|---:|
| Three reviewers with agreement | 0.404 | 0.400 | 0 of 2 | 145.5s | 105.1k |
| One ranker, otherwise same profile | 0.455 | 0.500 | 0 of 2 | 75.2s | 28.7k |

Both voting runs needed reconciliation. This small check does not support a claim that voting improves accuracy; the provisional development choice is the single-ranker variant. It does not isolate the other new features. Model comparison and held-out evaluation remain pending; 14B was not installed locally. Local timing includes possible server queueing/cache effects and is not comparable to the Colab table. [Development summaries, configs and caveats](results_summary/accuracy_dev_2026-11-10/README.md) are saved without raw dataset text.

### Trained history scorer: scorer-only check (November 12, 2026)

`shared/trained_scorer_experiment.json` swaps the frozen reranker for a small scorer **fitted to rjdfit labels** (`shared/trained_scorer.py`). This departs from the "nothing is trained" premise above and applies only to that config. With LLM reviews disabled it scored nDCG@5 **0.785 in resume-grouped cross-validation (250 pools, interval 0.754 to 0.813)**, 0.816 on 10 dev pools, 0.780 on the original 28 eval pools and 0.751 on the 12 prospective pools. Random ordering scores about 0.46 and the best frozen LLM pipeline 0.568 on the original 28.

Most of the gain comes from a dataset regularity: rjdfit reuses 351 postings, and how often other resumes were labeled a fit for a posting predicts its label without reading the resume (0.76 to 0.82 alone). The scorer does not transfer to unseen postings, so the web application keeps the frozen reranker. The 0.80 target is not established and the two architectures are identical in this check.

Both full pipelines (this scorer plus Qwen3 4B reviews at review weight 0.25) were then run on the 10 dev pools, with no failed runs:

| Dev, 10 resumes | nDCG@5 | 95% interval | Median time | Median tokens |
|---|---:|---|---:|---:|
| Scorer alone, no LLM | 0.816 | 0.738 to 0.896 | under 1s | 0 |
| Orchestrated with reviews | 0.793 | 0.730 to 0.860 | 2,571s | 260,040 |
| Single agent with reviews | 0.772 | 0.672 to 0.866 | 593s | 53,391 |

**The reviews did not improve the scorer's ranking.** Orchestrated minus single was +0.021 (interval -0.026 to +0.083; better on 2 resumes, worse on 3, tied on 5), so no orchestrator advantage is established, at about 4.3 times the time and 4.9 times the tokens. Development calibration chose review weight 0.0 for both architectures, which makes them identical to the scorer. Reviewers abstained on 51% (single) and 60% (orchestrated) of assessments. Timing is from a 6 GB laptop GPU shared with the deployed stack and is not comparable to the Colab tables. No held-out run was made with reviews. [Details and caveats](results_summary/trained_scorer_2026-11-12/README.md).

### Results from the original workload (superseded)

Before the switch we ran the full 96-run comparison on our own 400 labels (Qwen3 4B through Ollama on a Colab A100). The raw files were removed from the repo and remain in git history. Summary:

| Jobs | Single P@5 | Multi P@5 | Single median time | Multi median time | Single tokens/run | Multi tokens/run |
|---|---:|---:|---:|---:|---:|---:|
| 20 | 0.433 | 0.383 | 13.4s | 51.9s | 32,676 | 90,944 |
| 50 | 0.317 | 0.317 | 33.4s | 197.6s | 76,572 | 214,775 |

Multi-agent was no more accurate at either size, was 4 to 6 times slower and used about 2.8 times the tokens, so the decision rule below was not met on that workload. These labels were made by Kevin, Ritvik and Aidan with the rubric, and the planned independent second review was never done.

## Repository layout

| Location | Purpose |
|---|---|
| [`orchestrator/`](orchestrator/) | Parallel extraction, independent source reviews, blind dispute audits, agreement-based fusion and historical voting controls. |
| [`single_agent/`](single_agent/) | Shared-reranker pipeline with one overall reviewer per pair, plus the historical one-call baseline. |
| [`shared/`](shared/) | Frozen neural reranker, source-cited pair assessments, shared prompts, model/accounting clients, development calibration, paired evaluation and tests. See [shared/README.md](shared/README.md). |
| [`colab/rjdfit_eval.ipynb`](colab/rjdfit_eval.ipynb) | Runs the whole rjdfit evaluation on a Colab GPU. |
| [`web/`](web/), [`desktop/`](desktop/) | Shortlist frontend (Next.js) and its Electron desktop wrapper. |
| [`results_summary/`](results_summary/) | Version-labeled comparison tables, per-resume metrics and manifests; raw source text stays outside version control. |
| [`data/`](data/) | Where the downloaded dataset and built pools go (git-ignored). See [`data/README.md`](data/README.md). |
| [`progress_update_2026-10.pptx`](progress_update_2026-10.pptx), [`585 Presentation.pptx`](585%20Presentation.pptx) | Progress update and original proposal slides. |

## Quick start

To try the app rather than the research evaluation, see [Resume matching web app](#resume-matching-web-app) (browser or desktop).

Run these from the repository root (Python 3.9 or newer).

```sh
python3 -m unittest discover -s shared -p 'test_*.py'   # offline, no models needed
pip install datasets -r requirements-reranker.txt
python3 -m shared.rjdfit_eval download
python3 -m shared.rjdfit_eval build --extra-dev 8 --extra-eval 12  # 10 dev, 12 prospective eval; original 28 retained
python3 -m shared.rjdfit_eval run --config shared/reranker_4b_experiment.json --architectures both --split dev --output results/pair_dev --execute
python3 -m shared.rjdfit_eval summarize results/pair_dev --split dev
python3 -m shared.rjdfit_eval calibrate results/pair_dev --output results/pair_tuned_config.json
python3 -m shared.rjdfit_eval run --config results/pair_tuned_config.json --architectures both --split eval --eval-cohort prospective --output results/pair_eval --execute
python3 -m shared.rjdfit_eval summarize results/pair_eval
```

Leave out `--execute` to print the plan without calling a model. `--resume` continues an interrupted run only when config, workload, prompts, code, architectures and repetitions match its manifest. Use a new output folder for every changed experiment.

For a GPU, open [`colab/rjdfit_eval.ipynb`](colab/rjdfit_eval.ipynb) in Colab, push your latest code first (it clones `origin/main`), pick a GPU runtime and choose **Run all**. It defaults to the shared-reranker 4B profile, enables up to three Ollama requests in parallel, reserves additional dev and prospective eval resumes, checks dev runs, calibrates weights on dev only, and evaluates the frozen config on the new cohort, saving runs to a separate Google Drive folder. Lower `PARALLEL` if GPU memory is insufficient.

Pick the model and pipeline with `--config`:

- `shared/reranker_resume_query_experiment.json`: a development candidate using the resume as query and posting as document, selected from a bounded instruction/input-direction check. The best cached-review replays were 0.434 orchestrated and 0.483 single, still below target; this is not held-out validation.
- `shared/reranker_4b_experiment.json` and `shared/reranker_14b_experiment.json`: current pair-scoring/review profiles. Both use the same pinned 0.6B reranker and differ in reviewer model size. Install the optional inference dependencies; the reranker downloads to git-ignored `data/model_cache/`. Have the reviewer model available in Ollama. These profiles have no held-out results yet.
- `shared/accuracy_4b_experiment.json` and `shared/accuracy_14b_experiment.json`: the historical voting pipeline with Qwen3 4B or 14B, 40,960-token contexts, a 4,000-token parser cap, three ranking roles and at most three concurrent requests. Pull the matching model into Ollama before running. Neither profile has new held-out results yet.
- The three older configs below explicitly retain the original single-ranker, sequential architecture. Current prompt and validation revisions still apply; historical results require their archived prompt/code snapshots.
- `shared/local_experiment.json`: `qwen3:4b-instruct-2507-q4_K_M` through Ollama at `http://127.0.0.1:11434`. No API key. API charges are $0. Hardware and electricity are not measured.
- `shared/local_14b_experiment.json`: `qwen3:14b-q4_K_M` (4-bit, thinking off, 40,960-token context) through Ollama, with the resume parser output cap raised to 4,000 tokens. Used for the 14B rerun; results go to a separate Drive folder.
- `shared/experiment.json`: OpenAI `gpt-4.1-mini-2025-04-14`. Needs `OPENAI_API_KEY` in your shell or a git-ignored `.env`. Prices are dated October 6, 2026: $0.40 input, $0.10 cached input and $1.60 output per million tokens ([source](https://developers.openai.com/api/docs/models/gpt-4.1-mini)). The budget guard is $20 per run command, checked between resumes.

## Team and responsibilities

| Member | Main responsibility |
|---|---|
| Aidan | Single-agent baseline and shared input/output format. |
| Kevin Do | Orchestration workflow and worker prompts. |
| Ritvik | Data, evaluation script and results. |

## Feedback received and responses

| Feedback received | Team response | Change |
|---|---|---|
| Add additional job datasets. | Accepted | First built a Greenhouse and Lever collection. Now evaluating on the public rjdfit dataset instead (see above). |
| Look into how Simplify matches candidates to jobs. | Accepted | Added a related-work note on its documented inputs. |
| Explain how token costs will be calculated. | Accepted | Per-call accounting, described below. |
| Find a labeled dataset and deviate from the proposal if needed. | Accepted | Switched to rjdfit. |
| Add job presorting. | Implemented in accuracy profiles | Deterministic BM25 orders complete postings using resume text. Every job survives; dataset labels and model-generated scores are excluded. This avoids retrieval recall loss while testing candidate-order effects. |
| Use reviewers that must agree. | Revised after voting underperformed | Current profiles use independent skills, requirements and evidence assessments for each job. Two agreeing review directions are needed to adjust relevance; unresolved judgments preserve the base score. Bounded dispute audits see no peer verdicts. Historical listwise voting remains a control. |
| Fine-tune prompts. | Implemented as prompt engineering | Shared fit definitions, source citations, omission-versus-conflict examples, full-resume verification and distinct review roles. Uncited claims become logged unknowns rather than influencing scores. No model weights are trained. |
| Aim for at least 0.80 nDCG@5 and higher orchestrator scores. | Explicit testable target | Equal development calibration grids, frozen eval settings, target reports, paired confidence intervals and separate reliability/abstention reporting. Requested targets do not become reported results. |
| Evaluate better models for jobs. | Dedicated reranker integrated | Pinned Qwen3-Reranker-0.6B supplies a score for every pair in both architectures. Matched reviewer-model profiles, controls, source-blind reviews and paired dev comparisons test whether the new scorer and orchestration help. |
| Run independent work in parallel. | Implemented in current and historical profiles | Neural scoring and evidence extraction overlap; source-based pair reviews run independently. At most three requests are active, with all retries and failures accounted for. Server/GPU capacity determines actual speedup. |

## Problem and motivation

A useful matcher should recommend relevant jobs and explain the fit without overlooking requirements or inventing qualifications. The **ML component** is LLM-based extraction and ranking. The **systems component** is measuring whether orchestration improves results enough to offset extra requests, latency and inference cost.

The data has no demographic labels, and the small sample will not support claims about hiring outcomes or fairness.

## Research questions and hypotheses

| Question | Hypothesis |
|---|---|
| **RQ1:** Does orchestration improve the relevance of the top five recommendations? | Separating extraction from ranking will improve ranking quality, especially for resumes that cover several kinds of experience. |
| **RQ2:** What extra latency and token cost does orchestration add? | It will usually cost more and take longer because it makes more LLM calls. |
| **RQ3:** Does the trade-off change with more jobs to choose from? | Larger pools will raise cost and may make specialized extraction more useful. |

A result favoring the single-agent approach is still a useful outcome.

## Related work

- **Simplify:** Its public description says matching considers profiles, skills, experience, preferences and interview responses. It does not describe its model or architecture, so we use it only as a product reference. [Simplify AI Job Search](https://simplify.jobs/ai-job-search)
- **AutoGen:** Wu et al. describe interacting, customizable agents. We use the idea of separate worker roles but study a fixed workflow and its overhead. [AutoGen paper, version 2](https://arxiv.org/abs/2308.08155v2)
- **Building effective agents:** Anthropic separates predefined workflows from LLM-directed agents and discusses quality, cost and latency trade-offs. [Anthropic engineering article](https://www.anthropic.com/engineering/building-effective-agents)

## Approach

Both current pipelines receive the same original resume, preferences and complete candidate pool, use the same pinned neural reranker and base LLM, and return five distinct job IDs with short explanations. The added workers are the experimental difference.

```mermaid
flowchart TD
    A[Resume and complete candidate pool] --> B[Shared frozen neural pair scorer]
    A --> C[Orchestrator evidence extraction]
    A --> D[One overall reviewer per pair]
    C --> E[Skills reviewer per pair]
    C --> F[Requirements reviewer per pair]
    C --> G[Evidence reviewer per pair]
    E --> H[Bounded blind audits of disputed pairs]
    F --> H
    G --> H
    B --> I[Same normalized relevance and fusion rule]
    D --> I
    H --> I
    I --> J[Five jobs and explanations per pipeline]
    J --> K[Paired evaluation and target report]
```

The diagram shows data dependencies; reviewers do not receive the neural score or peer conclusions. The single-agent pipeline applies one overall reviewer to each pair. The orchestrator runs extraction and three specialized pair reviews, requiring directional agreement before adjusting semantic relevance. Additional audits remain independent. See the [orchestrator README](orchestrator/README.md) for exact agreement and fusion rules.

Both systems use percentile-normalized semantic relevance and an initial review weight of 0.25. Unknown or unsupported judgments abstain; invented source IDs fail validation. The controller logs corrections when a reviewer labels an uncited claim as supported/contradicted or supplies a grade without corresponding evidence. These corrections and abstentions are reported alongside accuracy. Source-ID validation checks that text exists; it cannot certify semantic correctness.

The current single-agent baseline is a multi-call pair-review system with one LLM role. The historical one-call baseline and full-pool voting workflow remain separate config-controlled comparisons. No model weights are trained. Resume rewriting, automatic applications and a production site remain out of scope.

## Evaluation plan

### Data and workload

`python3 -m shared.rjdfit_eval build` groups the dataset by resume. It keeps resumes that have at least 8 labeled jobs, at least 2 of them Potential or Good Fit, drops pairs whose duplicate rows disagree on the label, and samples up to 20 jobs per resume. It then picks 30 resumes (seed 585): the first 2 are dev and the other 28 are eval. `--extra-dev 8` appends eight new dev resumes beyond the original 30, preserving all original held-out pools. Pool construction is deterministic for fixed inputs, seed and rules. The built pools are in `data/rjdfit_workload/pools.jsonl` (git-ignored, regenerate with the two commands above).

Each run gives one matcher one resume plus that resume's pool, in a shuffled order that is paired across the two architectures. Both matchers see the full pool. The current reranker scores every candidate and reviewers assess each pair separately. Historical BM25 ordering also retains every job. Failed or invalid final runs score zero; independent review abstentions are reported explicitly.

### Model selection, calibration and ablations

Use additional development resumes before model selection. Calibrate the review weight from cached dev predictions over `[0, 0.1, 0.25, 0.4, 0.6]` independently for both systems. The calibrator rejects evaluation labels, verifies prediction-input hashes and requires at least five dev resumes by default. Evaluation is blocked if it overlaps recorded calibration resumes. Freeze the selected config, prompts and code before eval.

```sh
python3 -m shared.rjdfit_eval benchmark \
  --configs shared/reranker_4b_experiment.json shared/reranker_14b_experiment.json \
  --architectures both --split dev --repetitions 1 --output results/reviewer_dev --execute

python3 -m shared.rjdfit_eval benchmark \
  --configs shared/reranker_4b_experiment.json --architectures both \
  --variants full reranker_only no_adjudication single_ranker serial \
  --split dev --repetitions 1 --output results/pair_ablation_dev --execute
```

Outputs include resolved configs, exact prompt/code/workload manifests, all calls and diagnostics, `model_comparison.csv`, provisional dev-only selection, and `target_report.json`. The neural-only control applies the same scorer without any LLM reviews to both systems. Additional controls isolate dispute audits, the number of review roles and concurrency. Historical listwise configs retain their own BM25/full-resume controls. [Shared evaluation documentation](shared/README.md) describes compatibility and accounting.

A two-resume development check is exploratory; temperature-zero repetitions may repeat and never create more independent resumes. The calibrator permits an explicit `--min-resumes 2` exploratory replay, but such a result cannot establish an accuracy gain. `benchmark --split eval` reports comparisons and never selects a model. Missing models, validation failures, corrected claims and unknowns remain visible. Use newly reserved, uninspected evaluation resumes before claiming a higher score or greater robustness. The original 28 eval resumes have already informed earlier analyses and now serve as regression checks. `build --extra-dev 8 --extra-eval 12` reserves new dev/eval cohorts without moving them; `--eval-cohort prospective` selects the new test set.

### Metrics

| Metric | Definition |
|---|---|
| nDCG@5 (main) | Graded ranking quality of the top five: Good Fit counts 3, Potential Fit counts 1, No Fit counts 0, divided by the best possible ordering of that pool. Invalid or duplicate job IDs get no credit. |
| Precision@5 | Share of the five picks labeled Potential or Good Fit. Shown next to a random-pick baseline (the pool's relevant share). |
| Top-1 hit rate | Whether the first pick is Potential or Good Fit. |
| Latency | Wall-clock seconds per resume, including retries. Median is reported. |
| Tokens and cost | Total tokens and estimated USD across every call and retry. |
| Failure rate | Share of runs that fail after per-call retries or unresolved historical ranking agreement. |
| Review corrections and abstentions | Share of pair assessments normalized to unknown for missing evidence, and all unknown assessments. Reported separately from pipeline failures. |

We report per-architecture means, paired differences by resume (how many resumes the orchestrated version wins, loses and ties), and a breakdown by pool size (`by_pool_size.csv`).

Provisional decision rule (unchanged): the orchestrated approach is worth it only if it gains at least 5 points on the main quality metric with mean cost and median latency each at most twice the baseline. Mixed or negative results are still results, and conclusions are limited to this dataset.

### How token costs are calculated

Each request log records the model, worker, input and output tokens, time, retry number and prices. Counts come from usage metadata, and prompts and intermediate results count again whenever another call receives them.

```text
call_cost = ((input_tokens - cached_tokens) × input_price
             + cached_tokens × cached_input_price
             + output_tokens × output_price) / 1,000,000
resume_cost = sum(call_cost for every call and retry used for that resume)
```

Local Ollama runs have $0 API charges. Hardware and electricity are not measured. Missing usage stays unknown, never free.

## Expected deliverables

- Source code for both matchers and the rjdfit evaluation, with offline tests.
- Versioned prompts and configs, and the Colab notebook that reproduces the run.
- Comparison tables (quality, latency, tokens, failures) and a few example resumes where one approach wins or fails.
- Final report and presentation.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| rjdfit labels may be noisy or machine-made, so scores measure agreement with those labels, not true fit | Say so in the report. Spot-check a sample of pairs by hand before drawing conclusions. |
| Messy resume and job text may break the orchestrator's line-ID evidence step | `shared/rjdfit_eval.py` splits text into short lines. Run the dev check first and read the failures. |
| High random baseline (about 0.6 precision@5) makes precision hard to read | Use nDCG@5 as the main metric and always show the random baseline. |
| Small model or long inputs cause failures or truncation | Dev check before the eval, one logged retry, and failures scored zero but kept in time and cost totals. |
| API cost | Local model by default. The cloud config has a $20 guard checked between resume runs. In-flight calls can exceed it; each benchmark profile/variant has its own budget. |

## Reproducibility

Each run's `manifest.json` records the config and prices, hashes of the workload and code, every prompt, and the start time. Raw model responses are saved under git-ignored `results/`, because they contain dataset text. Diagnostics preserve raw/normalized semantic scores, exact source citations, corrected/abstaining assessments, blind audits and final fusion, as well as historical presort orders and voting rounds. Per-call logs identify the actual worker model and prices; concurrent calls are logged when they finish. Historical matching and evaluation use the Python standard library, plus `datasets` for downloading and Ollama for local inference. The new neural scorer additionally needs the optional dependencies in `requirements-reranker.txt`; runtime device, dtype and library versions are recorded with its calls. Concurrency in Python overlaps requests; Ollama may serialize them unless configured with enough server and memory capacity.

AI assistance materially contributed to the implementation, prompts, tests and these instructions.

## References

1. [Simplify: AI Job Search](https://simplify.jobs/ai-job-search) for a public description of matching inputs.
2. [Wu et al.: AutoGen, v2](https://arxiv.org/abs/2308.08155v2) for background on agent roles.
3. [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) for workflow design trade-offs.
4. [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) is the labeled dataset we evaluate on. License and labeling method are not stated on its page.
5. [OpenAI: gpt-4.1-mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini) for the cloud model and prices.

6. [Qwen3-Reranker-0.6B model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) describes the frozen reranking model and inference protocol; its retrieval benchmarks do not establish resume-matching quality.
