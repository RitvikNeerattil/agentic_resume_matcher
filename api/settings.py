"""Server-only settings shared by API and worker."""
import os
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
RETENTION = 3600
MAX_UPLOAD = 3 * 1024 * 1024
MAX_BODY = 4 * 1024 * 1024
MAX_TEXT = 30_000


def mode():
    value = os.getenv('MATCH_MODE', 'demo')
    if value not in ('demo', 'live'):
        raise ValueError('MATCH_MODE must be demo or live')
    return value


@lru_cache(maxsize=4)
def _connection(url, socket_timeout):
    from redis import Redis
    # Warm API instances reuse a connection pool; workers keep a blocking queue
    # timeout so long RQ waits do not reconnect repeatedly.
    return Redis.from_url(url, socket_connect_timeout=5, socket_timeout=socket_timeout,
                          health_check_interval=30, max_connections=32)


def connection(*, socket_timeout=None):
    return _connection(os.getenv('REDIS_URL', 'redis://localhost:6379/0'), socket_timeout)


def queue(redis):
    from rq import Queue
    from rq.serializers import JSONSerializer
    return Queue('matches', connection=redis, serializer=JSONSerializer)
