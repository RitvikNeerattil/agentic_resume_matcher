# Shared matching and evaluation tools

[`common.py`](common.py) supplies the model client, input/output validation, retries and accounting. [`presort.py`](presort.py) provides lossless BM25 ordering. [`rank.txt`](rank.txt) defines the evidence-first rubric shared by the single-agent baseline and all orchestrated rankers. [`rjdfit_eval.py`](rjdfit_eval.py) builds labeled pools, runs paired experiments and reports results.

## Model and pipeline profiles

| Config | Model | Pipeline |
|---|---|---|
| `accuracy_4b_experiment.json` | Qwen3 4B instruct, q4_K_M | Presort, full resume, parallel extraction, three ranking votes |
| `accuracy_14b_experiment.json` | Qwen3 14B, q4_K_M, thinking off | Same accuracy pipeline and parser/context limits |
| `local_experiment.json` | Qwen3 4B instruct, q4_K_M | Original sequential, single-ranker architecture |
| `local_14b_experiment.json` | Qwen3 14B, q4_K_M, thinking off | Original architecture, larger parser cap |
| `experiment.json` | GPT-4.1 mini | Original architecture; requires API key and token billing |

Both accuracy profiles use a 4,000-token parser cap and 40,960-token context. The supplied 4B and 14B models differ in more than parameter count, so their comparison tests these concrete model configurations, not an isolated model-size effect. Models must already be available in Ollama. The historical results in the root README predate these accuracy profiles and revised prompts. A [two-resume 4B development check](../results_summary/accuracy_dev_2026-11-10/README.md) found lower nDCG@5 for voting than for one ranker; no improved accuracy is claimed. New model comparison and held-out evaluation remain pending.

## Paired model comparison

Build the pools first using the [data instructions](../data/README.md). Then compare configs on development resumes:

```sh
python3 -m shared.rjdfit_eval benchmark \
  --configs shared/accuracy_4b_experiment.json shared/accuracy_14b_experiment.json \
  --architectures both --split dev --repetitions 3 \
  --output results/model_dev --execute
```

Omit `--execute` for a dry plan. The default architecture is `orchestrated`; `both` includes the one-call baseline for each model. Each experiment gets identical resume pools and paired seeded job shuffles, with failures scored zero. Profiles run sequentially; within the accuracy orchestrator, independent workers overlap up to `max_workers`. This avoids mixing separate experiment loads when measuring latency.

Outputs:

- Per-profile/variant folders containing the resolved `config.json`, `manifest.json` (config, prices, workload/code hashes and exact prompts) and `runs.jsonl` (outputs, calls, failures, metrics and diagnostics).
- `model_comparison.csv`: nDCG@5, precision@5, top-1 relevance, failure rate, median tokens/time, mean known cost, and paired nDCG differences against the first config/variant for each architecture. The 95% bootstrap interval resamples resumes, keeping repeated runs together. With one resume, interval fields remain empty.
- `selection.json`: provisional highest-dev-nDCG profile per architecture, breaking exact ties by fewer failures, lower latency and experiment name. `--split eval` writes no selection. Profiles whose runs all fail are never selected. Inspect failed/missing models and uncertainty before accepting a provisional choice.

Only two resumes are in the current dev split. Treat selection and bootstrap intervals as exploratory; more repetitions do not create independent resumes, and temperature-zero runs may repeat exactly. Freeze prompts and the chosen config before running held-out evaluation in a new directory. Do not choose a model by the held-out results. Run the selected variant directly using its exported `config.json`, so its resolved settings are preserved.

Use `--resume` only for interrupted runs with exactly the same config, workload, prompts, code, architecture schedule and repetitions. The original manifest is preserved, and already incurred known costs count toward the resumed budget. Budget checks happen between resumes, not between in-flight requests. Each profile/variant uses its own configured budget, so a benchmark's total possible spend scales with its experiment count. Unknown usage/cost remains unknown.

## Isolate the feedback changes

```sh
python3 -m shared.rjdfit_eval benchmark \
  --configs shared/accuracy_4b_experiment.json \
  --variants full no_presort single_ranker parsed_only serial \
  --split dev --repetitions 3 --output results/ablation_dev --execute
```

Variants override only the named setting in the supplied config:

| Variant | Change from the supplied profile |
|---|---|
| `full` | No override |
| `no_presort` | Preserve the shuffled input order |
| `single_ranker` | Use one ranker without role prompts or agreement checks |
| `parsed_only` | Omit the full resume from ranking calls |
| `serial` | At most one active request |

Start from an accuracy profile to make these useful ablations. Presorting retains every candidate, so there is no retrieval cutoff or recall metric. Labels are used only after matching. The full system has different prompts, context and call counts from the historical architecture; compare ablations before attributing any improvement to one feature.

## Evaluate stronger job rankers while holding extraction fixed

Copy a config to a new filename and add `worker_overrides`. For example, keep the 4B model for extraction but use the existing 14B model for all ranking workers:

```json
{
  "worker_overrides": {
    "rank": {
      "model": "qwen3:14b-q4_K_M",
      "think": false,
      "prices_per_million": {"input": 0, "cached_input": 0, "output": 0}
    }
  }
}
```

This is a fragment to add to a complete local accuracy config. `rank` applies to the skills, constraints and overall reviewers, as well as the single-ranker variant. Exact worker names (`rank_skills`, `rank_constraints`, `rank_overall`) override that family setting. `resume`, `requirements` and `baseline` can be overridden separately. A changed model must supply its own `prices_per_million`; prices are never silently inherited for a different model. `output_limits` overrides merge with the base limits. Provider, URL, context, thinking, seed and timeout settings can also be set per worker; supply settings appropriate to the selected provider.

Compare the base and copied configs with `benchmark --configs ...`. Logs record the actual model and prices for each call. Same-model reviewers have correlated errors; optional distinct reviewer models are an experiment, not a guarantee that consensus is correct. Hosted models incur token charges; local costs exclude hardware and electricity.

## Tests

```sh
python3 -m unittest discover -s shared -p 'test_*.py'
```

Tests run offline with fake transports and verify contracts, evidence, candidate retention, actual parallel control flow, agreement bounds, worker-specific billing and paired evaluation. They do not establish ranking accuracy. See the [orchestrator README](../orchestrator/README.md) for detailed agreement semantics.
