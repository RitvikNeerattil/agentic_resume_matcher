"""Deterministic BM25 ordering. Every candidate survives; labels are never read."""
import math
import re
from collections import Counter

STOP = set('a an and are as at be by for from in is it of on or that the this to with you your '
           'we our will have has job work experience required preferred skills ability'.split())
ALIASES = {'js': 'javascript', 'py': 'python', 'postgres': 'postgresql',
           'dotnet': '.net', 'csharp': 'c#', 'cpp': 'c++'}


def tokens(text):
    words = re.findall(r'\.net\b|[a-z0-9]+(?:[+#]+|(?:[.-][a-z0-9]+)*)', text.casefold())
    return [ALIASES.get(word, word) for word in words if word not in STOP]


def presort_jobs(resume, jobs):
    """Order complete postings by lexical relevance without filtering the pool.

    Only descriptions and optional titles are indexed. The resume is the query;
    preferences remain explicit evidence for the LLM rather than bag-of-words.
    Job ID breaks ties, making the result independent of input permutation.
    """
    documents = [Counter(tokens(j.get('title', '') + '\n' + j['description'])) for j in jobs]
    lengths = [sum(d.values()) for d in documents]
    average = sum(lengths) / len(lengths) if lengths else 1
    frequencies = Counter(word for doc in documents for word in doc)
    query = set(tokens(resume))
    scored = []
    for job, doc, length in zip(jobs, documents, lengths):
        score = 0.0
        for word in sorted(query & doc.keys()):
            frequency = doc[word]
            inverse = math.log(1 + (len(jobs) - frequencies[word] + .5) / (frequencies[word] + .5))
            score += inverse * frequency * 2.5 / (frequency + 1.5 * (.25 + .75 * length / (average or 1)))
        scored.append((job, score))
    scored.sort(key=lambda item: (-item[1], item[0]['job_id']))
    return [job for job, _ in scored], {job['job_id']: round(score, 8) for job, score in scored}
