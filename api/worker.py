"""RQ entrypoint for managed container workers and local development."""
from rq import Worker
from rq.serializers import JSONSerializer
from .settings import connection, queue

if __name__ == '__main__':
    redis = connection()
    Worker([queue(redis)], connection=redis, serializer=JSONSerializer).work()
