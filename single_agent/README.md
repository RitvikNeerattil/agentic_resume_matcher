# Single-agent baseline

This is the one-call comparison pipeline. It sends the cleaned resume, preferences and every candidate job description to the model in one call. The shared ranking prompt asks for five ranked job IDs with grounded explanations, and the shared client validates the response and records tokens, billed cost, latency and any retry.

It shares input cleanup, the core ranking rubric and final validation with the orchestrator. Within a supplied profile both methods use the same base model unless worker overrides are configured. The accuracy orchestrator also uses role prompts, full-resume verification, presorted/rotated candidate orders and consensus, so the enhanced comparison changes more than call structure. All supplied configs set `output_limits.baseline` equal to `output_limits.rank`. A successful run normally takes one call. An invalid response or request failure can add one logged retry.

```python
from single_agent import match
output = match(client, resume_text, preferences, jobs)
```

`jobs` is a list of dicts with a `job_id` and a `description`.

To compare it with the orchestrator on the rjdfit dataset, from the repository root:

```sh
python3 -m shared.rjdfit_eval run --config shared/accuracy_4b_experiment.json --architectures both --split dev --output results/dev --execute
```

Use a new output folder each time. For the cloud model, use `--config shared/experiment.json` and set `OPENAI_API_KEY`. See the [main README](../README.md) for the full evaluation and the Colab notebook, and [`orchestrator/README.md`](../orchestrator/README.md) for the other pipeline.

For paired model selection and feature ablations, see [shared/README.md](../shared/README.md). The baseline always receives the entire shuffled pool and does not apply presorting or consensus. Changing the shared rubric affects both architectures; historical benchmark numbers used the previous prompt snapshots.
