"""Bake only pinned public reranker assets into a deployment image."""
import json
import re
import sys
from pathlib import Path


def cache_model(config_path, cache_dir):
    from huggingface_hub import snapshot_download
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))['reranker']
    revision = config.get('revision', '')
    if not re.fullmatch(r'[a-f0-9]{40}', revision):
        raise ValueError('The deployment reranker must use a pinned commit revision.')
    snapshot_download(config['model'], revision=revision, cache_dir=cache_dir, token=False,
                      allow_patterns=['config.json', 'generation_config.json', 'model*.safetensors',
                                      'model.safetensors.index.json', 'tokenizer*', 'merges.txt', 'vocab.json'])
    print('Pinned reranker assets cached in deployment image.')


if __name__ == '__main__':
    cache_model(sys.argv[1], sys.argv[2])
