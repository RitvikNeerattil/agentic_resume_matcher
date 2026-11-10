FROM python:3.11-slim-bookworm AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY api/requirements.txt /app/api/requirements.txt
RUN pip install -r api/requirements.txt && useradd --uid 10001 --create-home matcher

FROM dependencies AS base
COPY api /app/api
COPY shared /app/shared
COPY orchestrator /app/orchestrator
COPY single_agent /app/single_agent
RUN mkdir -p /app/data/model_cache && chown -R matcher:matcher /app
USER matcher
ENV PORT=8000
EXPOSE 8000
CMD ["python", "-c", "import os, uvicorn; uvicorn.run('api.main:app', host='0.0.0.0', port=int(os.environ.get('PORT', '8000')), access_log=False)"]

# Optional heavier worker image; the API and demo worker need no model libraries.
FROM dependencies AS model-dependencies
RUN pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install transformers==4.57.3 safetensors==0.6.2

# Cache this layer by model revision/config, independently of application code.
FROM model-dependencies AS cached-model
COPY shared/reranker_4b_experiment.json /tmp/match-config.json
COPY deploy/cache_model.py /tmp/cache_model.py
RUN python /tmp/cache_model.py /tmp/match-config.json /opt/model_cache

# Local inference uses a writable persistent cache volume and can download models.
FROM model-dependencies AS inference
COPY --from=base --chown=matcher:matcher /app /app
USER matcher
CMD ["python", "-m", "api.worker"]

# Vercel daemons have ephemeral disk. Ship the frozen weights in an image layer.
FROM inference AS vercel-worker
COPY --from=cached-model --chown=matcher:matcher /opt/model_cache /opt/model_cache
ENV RERANKER_CACHE_DIR=/opt/model_cache HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
