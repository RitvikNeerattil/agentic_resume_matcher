"""Trained pair scorer: text similarity plus the label history of the same posting.

Unlike every other component in this project, this scorer is FITTED to labeled
rjdfit pairs. It combines three signals in two small logistic models:

  * TF-IDF cosine similarity between the resume and the posting;
  * how often OTHER training resumes were labeled a fit for this exact posting;
  * the same history restricted to the training resumes most similar to this one.

The last two only exist for postings seen during training. rjdfit reuses a few
hundred postings across thousands of rows, and its labels depend strongly on the
posting, so they carry most of the measured gain. For an unseen posting (every
posting in the web application) the scorer falls back to text similarity and a
global base rate. Report it as a dataset-specific scorer, not as general matching.

Inference and training use only the Python standard library. The fitted artifact
holds bag-of-words vectors derived from dataset resumes, so it stays in git-ignored
`data/`; regenerate it with `python -m shared.rjdfit_eval train-scorer`.
"""
import hashlib
import json
import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

from shared.common import ROOT
from shared.presort import tokens

FEATURES = ('cosine', 'prior_relevant', 'prior_good', 'history_count',
            'knn_relevant', 'knn_good', 'nearest_similarity')
NEIGHBORS = 10      # most similar training resumes consulted per posting
SHRINK = 2.0        # pseudo-observations pulling sparse histories to the base rate
KNN_SHRINK = 0.2
TERMS = 400         # strongest TF-IDF terms kept per text
VERSION = 1


def text_key(text):
    """Identify a text independently of whitespace and letter case."""
    return hashlib.sha256(' '.join(text.split()).casefold().encode()).hexdigest()


def fit_idf(texts):
    frequency = Counter(word for text in texts for word in set(tokens(text)))
    return {word: round(math.log((1 + len(texts)) / (1 + count)) + 1, 4)
            for word, count in sorted(frequency.items()) if count >= 2}


def vector(text, idf):
    """Unit-length sublinear TF-IDF vector as a sparse dict."""
    counts = Counter(word for word in tokens(text) if word in idf)
    weights = {word: (1 + math.log(count)) * idf[word] for word, count in counts.items()}
    top = sorted(weights.items(), key=lambda item: (-item[1], item[0]))[:TERMS]
    norm = math.sqrt(sum(weight * weight for _, weight in top)) or 1.0
    return {word: round(weight / norm, 4) for word, weight in top}


def dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b[word] for word, weight in a.items() if word in b)


def pair_features(cosine, seen, base):
    """`seen` holds (similarity to a training resume, that resume's gain) for this posting."""
    count = len(seen)
    prior = (sum(gain > 0 for _, gain in seen) + SHRINK * base[0]) / (count + SHRINK)
    prior_good = (sum(gain == 2 for _, gain in seen) + SHRINK * base[1]) / (count + SHRINK)
    nearest = sorted(seen, key=lambda item: (-item[0], item[1]))[:NEIGHBORS]
    weight = sum(similarity for similarity, _ in nearest)
    knn = (sum(s for s, gain in nearest if gain > 0) + KNN_SHRINK * prior) / (weight + KNN_SHRINK)
    knn_good = (sum(s for s, gain in nearest if gain == 2) + KNN_SHRINK * prior_good) / (weight + KNN_SHRINK)
    return [cosine, prior, prior_good, min(count, 30) / 30, knn, knn_good,
            nearest[0][0] if nearest else 0.0]


def solve(matrix, vector_):
    """Gaussian elimination with partial pivoting for the small Newton systems."""
    size = len(vector_)
    rows = [matrix[i][:] + [vector_[i]] for i in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(rows[r][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for r in range(column + 1, size):
            factor = rows[r][column] / rows[column][column]
            for c in range(column, size + 1):
                rows[r][c] -= factor * rows[column][c]
    result = [0.0] * size
    for r in range(size - 1, -1, -1):
        result[r] = (rows[r][size] - sum(rows[r][c] * result[c] for c in range(r + 1, size))) / rows[r][r]
    return result


def fit_logistic(rows, targets, penalty=1.0, iterations=25):
    """L2-regularized logistic regression by Newton's method on standardized features."""
    width = len(rows[0])
    mean = [sum(row[i] for row in rows) / len(rows) for i in range(width)]
    scale = [math.sqrt(sum((row[i] - mean[i]) ** 2 for row in rows) / len(rows)) or 1.0 for i in range(width)]
    data = [[1.0] + [(row[i] - mean[i]) / scale[i] for i in range(width)] for row in rows]
    weights = [0.0] * (width + 1)
    for _ in range(iterations):
        gradient = [penalty * w for w in weights]
        gradient[0] = 0.0  # the intercept is not penalized
        hessian = [[(penalty if i == j and i else 0.0) for j in range(width + 1)] for i in range(width + 1)]
        for row, target in zip(data, targets):
            z = sum(w * x for w, x in zip(weights, row))
            p = 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))
            error, curvature = p - target, max(p * (1 - p), 1e-6)
            for i in range(width + 1):
                gradient[i] += error * row[i]
                scaled = curvature * row[i]
                for j in range(i, width + 1):
                    hessian[i][j] += scaled * row[j]
        for i in range(width + 1):
            for j in range(i):
                hessian[i][j] = hessian[j][i]
        step = solve(hessian, gradient)
        weights = [w - s for w, s in zip(weights, step)]
        if max(abs(s) for s in step) < 1e-7:
            break
    return {'intercept': weights[0], 'weights': weights[1:], 'mean': mean, 'scale': scale}


def probability(head, row):
    z = head['intercept'] + sum(w * (x - m) / s for w, x, m, s in
                                zip(head['weights'], row, head['mean'], head['scale']))
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def build_history(by_resume, order, members):
    """Posting key -> [(training resume index, gain)] using only `members`."""
    history = {}
    for index in members:
        for job, gain in by_resume[order[index]].items():
            history.setdefault(text_key(job), []).append((index, gain))
    return history


def base_rates(history):
    gains = [gain for rows in history.values() for _, gain in rows]
    return [sum(g > 0 for g in gains) / len(gains), sum(g == 2 for g in gains) / len(gains)]


def fit(by_resume, seed=585, folds=5):
    """Fit on {resume text: {posting text: gain 0/1/2}}.

    Model features for each training row come from histories that exclude that
    row's own resume fold, so the classifier never sees a label through its own
    history feature and the features match what an unseen resume gets.
    """
    order = sorted(by_resume)
    if len(order) < folds * 2:
        raise ValueError('Too few training resumes')
    idf = fit_idf(order + sorted({job for jobs in by_resume.values() for job in jobs}))
    resumes = [vector(text, idf) for text in order]
    jobs = {job: vector(job, idf) for jobs_ in by_resume.values() for job in jobs_}
    cache = {}

    def similarity(a, b):
        pair = (a, b) if a < b else (b, a)
        if pair not in cache:
            cache[pair] = dot(resumes[a], resumes[b])
        return cache[pair]

    shuffled = list(range(len(order)))
    random.Random(seed).shuffle(shuffled)
    rows, relevant, good = [], [], []
    for fold in range(folds):
        held = set(shuffled[fold::folds])
        history = build_history(by_resume, order, [i for i in shuffled if i not in held])
        base = base_rates(history)
        for index in sorted(held):
            for job, gain in sorted(by_resume[order[index]].items()):
                seen = [(similarity(index, other), g) for other, g in history.get(text_key(job), [])]
                rows.append(pair_features(dot(resumes[index], jobs[job]), seen, base))
                relevant.append(float(gain > 0))
                good.append(float(gain == 2))
    history = build_history(by_resume, order, range(len(order)))
    return {'version': VERSION, 'features': list(FEATURES), 'idf': idf,
            'resume_keys': [text_key(text) for text in order], 'resume_vectors': resumes,
            'history': history, 'base': base_rates(history),
            'heads': {'relevant': fit_logistic(rows, relevant), 'good': fit_logistic(rows, good)},
            'training': {'resumes': len(order), 'pairs': len(rows), 'postings': len(history),
                         'seed': seed, 'folds': folds}}


class HistoryScorer:
    def __init__(self, artifact):
        if artifact.get('version') != VERSION or artifact.get('features') != list(FEATURES):
            raise ValueError('Scorer artifact does not match this code; retrain it')
        self.artifact = artifact

    def score(self, resume, preferences, jobs):
        """Score every job in [0, 1]: expected nDCG gain (potential 1, good 3) divided by 3.

        Preferences are not used. A resume that is itself in the training table is
        excluded from every history lookup, so its own labels cannot be read back.
        """
        a = self.artifact
        own = text_key(resume)
        query = vector(resume, a['idf'])
        similarities = {}
        rows = []
        for job in sorted(jobs, key=lambda j: j['job_id']):
            text = ((job['title'] + '\n') if job.get('title') else '') + job['description']
            history = a['history'].get(text_key(job['description']), [])
            seen = []
            for index, gain in history:
                if a['resume_keys'][index] == own:
                    continue
                if index not in similarities:
                    similarities[index] = dot(query, a['resume_vectors'][index])
                seen.append((similarities[index], gain))
            features = pair_features(dot(query, vector(text, a['idf'])), seen, a['base'])
            relevant = probability(a['heads']['relevant'], features)
            good = min(probability(a['heads']['good'], features), relevant)
            rows.append({'job_id': job['job_id'], 'score': (relevant + 2 * good) / 3,
                         'history_count': len(seen), 'input_tokens': 0, 'windows': 1})
        return rows


@lru_cache(maxsize=2)
def _load(path, modified):
    raw = Path(path).read_bytes()
    return HistoryScorer(json.loads(raw)), hashlib.sha256(raw).hexdigest()


def load(config):
    """Return (scorer, artifact sha256) for a `reranker` config section."""
    path = Path(config.get('model_path', 'data/scorer/model.json'))
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise ValueError('Trained scorer artifact is missing; run: python -m shared.rjdfit_eval train-scorer')
    return _load(str(path), path.stat().st_mtime_ns)
