"""Create local application settings without overwriting existing API credentials."""
import re
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ensure_settings(path, defaults):
    current = path.read_text(encoding='utf-8') if path.exists() else ''
    values = {}
    for line in current.splitlines():
        name, sep, value = line.partition('=')
        if sep and re.fullmatch(r'[A-Z_]+', name.strip()):
            values[name.strip()] = value.strip().strip('\"\'')
    missing = {key: value for key, value in defaults.items() if key not in values}
    if missing:
        path.write_text(current.rstrip() + '\n' + '\n'.join(f'{k}={v}' for k, v in missing.items()) + '\n', encoding='utf-8')
        path.chmod(0o600)
    return {**defaults, **values}


if __name__ == '__main__':
    settings = ensure_settings(ROOT / '.env', {
        'API_SECRET': secrets.token_hex(32), 'MATCH_MODE': 'demo', 'WORKER_TARGET': 'base',
    })
    ensure_settings(ROOT / 'web/.env.local', {
        'MATCH_API_URL': 'http://127.0.0.1:8000', 'API_SECRET': settings['API_SECRET'],
    })
    print('Local application settings are ready. Existing values were preserved.')
    print('Start Docker with: docker compose up --build')
