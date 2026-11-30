"""Single vs orchestrated matching on the public rjdfit dataset (labeled resume/job pairs).

Each resume in rjdfit appears with many job descriptions, each labeled
"No Fit" / "Potential Fit" / "Good Fit". For every selected resume we build a
pool from its labeled postings, ask both matchers for the top five, and score
the rankings against those labels. No hand labeling is needed.

  python -m shared.rjdfit_eval download
  python -m shared.rjdfit_eval build data/rjdfit/rjdfit_train.csv data/rjdfit/rjdfit_test.csv
  python -m shared.rjdfit_eval run --config shared/local_experiment.json --output results/rjdfit_local --execute
  python -m shared.rjdfit_eval summarize results/rjdfit_local
"""
import argparse
import csv
import copy
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from shared.common import Client, ROOT, clean, digest
from shared.assessment import fused_rows
from orchestrator import match as orchestrated_match
from single_agent import match as single_match

POOLS = ROOT / 'data/rjdfit_workload/pools.jsonl'
DATA = ROOT / 'data/rjdfit'
GAIN = {'no fit': 0, 'potential fit': 1, 'good fit': 2}


def prompt_snapshot():
    """Every prompt either pipeline uses, so a run records exactly what the models were told."""
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding='utf-8')
            for directory in ('shared', 'orchestrator/prompts')
            for p in sorted((ROOT / directory).glob('*.txt'))}


def cmd_download(args):
    """Fetch the public dataset from Hugging Face into data/rjdfit/ (needs `pip install datasets`)."""
    from datasets import load_dataset
    data = load_dataset('cnamuangtoun/resume-job-description-fit')
    DATA.mkdir(parents=True, exist_ok=True)
    for split, name in (('train', 'rjdfit_train.csv'), ('test', 'rjdfit_test.csv')):
        data[split].to_csv(DATA / name)
    print(f'Saved {len(data["train"])} + {len(data["test"])} rows to {DATA}')


def structure(text, limit=300):
    """Turn messy PDF-style text into short lines so line-ID evidence selection works.

    rjdfit text has hard wraps and run-on sentences ("...analytics.Adept in..."),
    so we flatten whitespace, split at sentence ends (with or without a space),
    and break any piece longer than `limit` characters at a comma or space.
    """
    flat = re.sub(r'\s+', ' ', text).strip()
    pieces = re.split(r'(?<=[.;!?])\s*(?=[A-Z0-9])', flat)
    lines = []
    for piece in pieces:
        piece = piece.strip()
        while len(piece) > limit:
            cut = piece.rfind(', ', 0, limit)
            if cut < limit // 2:
                cut = piece.rfind(' ', 0, limit)
            if cut <= 0:
                cut = limit
            lines.append(piece[:cut + 1].strip())
            piece = piece[cut + 1:].strip()
        if piece:
            lines.append(piece)
    return '\n'.join(lines)


def read_rows(paths):
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))  # a C long is 32-bit on Windows
    rows = []
    for path in paths:
        with open(path, encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            missing = {'resume_text', 'job_description_text', 'label'} - set(reader.fieldnames or [])
            if missing:
                raise SystemExit(f'{path}: missing columns {sorted(missing)}')
            rows.extend(reader)
    return rows


def build_pools(rows, resumes=30, min_pool=8, max_pool=20, min_relevant=2, seed=585):
    """Group labeled rows by resume and sample a fixed-size pool for each chosen resume."""
    labels = {}
    for r in rows:
        label = r['label'].strip().lower()
        if label not in GAIN:
            raise SystemExit('Unexpected label: ' + r['label'])
        labels.setdefault((r['resume_text'], r['job_description_text']), set()).add(label)
    by_resume = defaultdict(dict)
    for (resume, job), seen in labels.items():
        if len(seen) == 1:  # drop pairs whose duplicate rows disagree
            by_resume[resume][job] = next(iter(seen))
    eligible = [(r, jobs) for r, jobs in by_resume.items()
                if len(jobs) >= min_pool and sum(GAIN[v] > 0 for v in jobs.values()) >= min_relevant]
    eligible.sort(key=lambda item: hashlib.sha256(item[0].encode()).hexdigest())
    rng = random.Random(seed)
    rng.shuffle(eligible)
    job_ids = {}
    pools = []
    for n, (resume, jobs) in enumerate(eligible[:resumes], 1):
        chosen = sorted(jobs, key=lambda j: hashlib.sha256(j.encode()).hexdigest())
        rng.shuffle(chosen)
        chosen = chosen[:max_pool]
        # Keep at least min_relevant positives after sampling.
        if sum(GAIN[jobs[j]] > 0 for j in chosen) < min_relevant:
            positives = [j for j in jobs if GAIN[jobs[j]] > 0][:min_relevant]
            chosen = positives + [j for j in chosen if j not in positives][:max_pool - len(positives)]
        pool = []
        for job in chosen:
            jid = job_ids.setdefault(job, f'D{len(job_ids) + 1:03}')
            pool.append({'job_id': jid, 'description': structure(job), 'label': jobs[job]})
        pools.append({'resume_id': f'P{n:02}', 'split': 'dev' if n <= 2 else 'eval',
                      'resume': structure(resume), 'pool': pool})
    return pools


def cmd_build(args):
    rows = read_rows(args.inputs)
    extra = args.extra_dev
    extra_eval = getattr(args, 'extra_eval', 0)
    if extra < 0 or extra_eval < 0:
        raise ValueError('Extra development/evaluation counts must be nonnegative')
    total = args.resumes + extra + extra_eval
    pools = build_pools(rows, total, args.min_pool, args.max_pool, args.min_relevant, args.seed)
    for pool in pools[args.resumes:args.resumes + extra]:
        pool['split'] = 'dev'
    for pool in pools[args.resumes + extra:]:
        pool.update(split='eval', evaluation_cohort='prospective')
    if len(pools) < total:
        print(f'Only {len(pools)} resumes met the pool rules (wanted {total}).')
    POOLS.parent.mkdir(parents=True, exist_ok=True)
    POOLS.write_text(''.join(json.dumps(p) + '\n' for p in pools), encoding='utf-8')
    sizes = [len(p['pool']) for p in pools]
    rel = [sum(GAIN[j['label'].lower()] > 0 for j in p['pool']) / len(p['pool']) for p in pools]
    chars = [len(p['resume']) for p in pools]
    jchars = [len(j['description']) for p in pools for j in p['pool']]
    print(f'{len(rows)} rows -> {len(pools)} pools ({sum(p["split"] == "dev" for p in pools)} dev) written to {POOLS}')
    print(f'pool size {min(sizes)}-{max(sizes)} | relevant share {statistics.mean(rel):.0%} | '
          f'resume chars median {statistics.median(chars):.0f} | job chars median {statistics.median(jchars):.0f}')
    lines = [p['resume'].count('\n') + 1 for p in pools]
    print(f'resume lines median {statistics.median(lines):.0f} (line IDs need several; check this is not 1)')


def load_pools():
    if not POOLS.exists():
        raise SystemExit('Run the build command first')
    return [json.loads(line) for line in POOLS.read_text(encoding='utf-8').splitlines()]


def score(run, pool):
    """nDCG@5 (graded), precision@5 and top-1 hit; failed or invalid output scores 0."""
    gains = {j['job_id']: GAIN[j['label'].lower()] for j in pool}
    ids, seen = [], set()
    if run['status'] == 'ok':
        for m in run['output'].get('matches', [])[:5]:
            jid = m.get('job_id') if isinstance(m, dict) else None
            if isinstance(jid, str) and jid in gains and jid not in seen:
                ids.append(jid)
                seen.add(jid)
            else:
                ids.append(None)  # invalid entries retain their original rank position
    discount = lambda i: 1 / math.log2(i + 2)
    dcg = sum((2 ** gains[j] - 1) * discount(i) for i, j in enumerate(ids) if j is not None)
    ideal = sum((2 ** g - 1) * discount(i) for i, g in enumerate(sorted(gains.values(), reverse=True)[:5]))
    return {'ndcg5': dcg / ideal if ideal else 0.0,
            'precision5': sum(gains[j] > 0 for j in ids if j is not None) / 5,
            'top1_relevant': float(bool(ids) and ids[0] is not None and gains[ids[0]] > 0),
            'random_precision5': sum(g > 0 for g in gains.values()) / len(gains)}


def run_pools(pools, config, architectures, repetitions, output, transport=None, execute=True, resume_run=False):
    if repetitions < 1 or not pools:
        raise ValueError('Supply at least one pool and one repetition')
    tuning_resumes = set(config.get('calibration', {}).get('resume_sha256', []))
    if any(p['split'] == 'eval' and digest(clean(p['resume'])) in tuning_resumes for p in pools):
        raise ValueError('Evaluation resumes overlap calibration data; use an independent evaluation set')
    runs_path = output / 'runs.jsonl'
    done = set()
    if runs_path.exists():
        if not resume_run:
            raise SystemExit('Output exists; pass --resume to continue or choose a new directory')
        done = {(r['resume_id'], r['repetition'], r['architecture']) for r in
                map(json.loads, runs_path.read_text(encoding='utf-8').splitlines())}
    methods = ['single', 'orchestrated'] if architectures == 'both' else [architectures]
    schedule = []
    for n, p in enumerate(pools):
        for rep in range(repetitions):
            order = methods[::-1] if (n + rep) % 2 else methods  # balance which method runs first
            schedule += [(p, rep, a) for a in order]
    print(f'{len(schedule)} runs over {len(pools)} resumes ({len(done)} already done)')
    if not execute:
        return
    manifest = {
        'config': config, 'workload_sha256': digest(pools), 'prompts': prompt_snapshot(),
        'code_sha256': {p.relative_to(ROOT).as_posix(): digest(p.read_text(encoding='utf-8'))
                        for d in ('shared', 'orchestrator', 'single_agent') for p in sorted((ROOT / d).glob('*.py'))}, 'architectures': methods,
        'repetitions': repetitions, 'started_at': datetime.now(timezone.utc).isoformat()}
    manifest_path = output / 'manifest.json'
    if runs_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        for key in ('config', 'workload_sha256', 'prompts', 'code_sha256', 'architectures', 'repetitions'):
            if previous.get(key) != manifest[key]:
                raise ValueError('Cannot resume with changed ' + key + '; choose a new output directory')
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    spent = sum(c['cost_usd'] or 0 for r in
                (map(json.loads, runs_path.read_text(encoding='utf-8').splitlines()) if runs_path.exists() else [])
                for c in r['calls'])
    for p, rep, arch in schedule:
        if (p['resume_id'], rep, arch) in done:
            continue
        if spent >= config['budget_usd']:
            raise SystemExit('Budget reached; completed runs preserved')
        jobs = [{'job_id': j['job_id'], 'description': j['description']} for j in p['pool']]
        random.Random(config['seed'] + int(p['resume_id'][1:]) * 10 + rep).shuffle(jobs)
        client = Client(config, transport)
        record = {'resume_id': p['resume_id'], 'split': p['split'], 'repetition': rep, 'architecture': arch,
                  'size': len(jobs), 'job_order': [j['job_id'] for j in jobs],
                  'evaluation_cohort': p.get('evaluation_cohort', 'historical')}
        start = time.perf_counter()
        try:
            matcher = single_match if arch == 'single' else orchestrated_match
            record['output'] = matcher(client, p['resume'], {}, jobs)
            record['status'] = 'ok'
        except Exception as exc:
            record.update(status='failed', error=type(exc).__name__, output={'matches': []})
        record.update(seconds=time.perf_counter() - start, calls=client.calls, diagnostics=client.diagnostics)
        known = all(c['cost_usd'] is not None for c in client.calls)
        record['cost_usd'] = sum(c['cost_usd'] for c in client.calls) if known else None
        record['scores'] = score(record, p['pool'])
        spent += sum(c['cost_usd'] or 0 for c in client.calls)
        with runs_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(p['resume_id'], arch, record['status'], f"ndcg5={record['scores']['ndcg5']:.2f}", flush=True)


def summarize(runs, split='eval'):
    groups = defaultdict(list)
    for r in runs:
        if r['split'] == split:
            groups[r['architecture']].append(r)
    rows = []
    for arch, g in sorted(groups.items()):
        tokens = [sum(c['usage']['prompt_tokens'] + c['usage']['completion_tokens'] for c in r['calls'])
                  if all(c['usage'] and 'prompt_tokens' in c['usage'] and 'completion_tokens' in c['usage']
                         for c in r['calls']) else None for r in g]
        costs = [r['cost_usd'] for r in g if r['cost_usd'] is not None]
        assessments = [review for r in g for reviews in r.get('diagnostics', {}).get('pair_reviews', {}).values()
                       for review in reviews.values()]
        rows.append({'architecture': arch, 'runs': len(g),
                     'ndcg5': statistics.mean(r['scores']['ndcg5'] for r in g),
                     'precision5': statistics.mean(r['scores']['precision5'] for r in g),
                     'top1_relevant': statistics.mean(r['scores']['top1_relevant'] for r in g),
                     'random_precision5': statistics.mean(r['scores']['random_precision5'] for r in g),
                     'median_seconds': statistics.median(r['seconds'] for r in g),
                     'median_tokens': statistics.median(tokens) if all(t is not None for t in tokens) else '',
                     'mean_cost_usd': statistics.mean(costs) if len(costs) == len(g) else '',
                     'failure_rate': sum(r['status'] != 'ok' for r in g) / len(g),
                     'review_assessments': len(assessments),
                     'corrected_review_rate': sum(bool(r.get('validation_notes')) for r in assessments) / len(assessments) if assessments else '',
                     'review_abstention_rate': sum(r['fit'] == 'unknown' for r in assessments) / len(assessments) if assessments else ''})
    paired = []
    by = defaultdict(dict)
    for r in runs:
        if r['split'] == split:
            by[r['resume_id']].setdefault(r['architecture'], []).append(r['scores']['ndcg5'])
    for rid, d in sorted(by.items()):
        if 'single' in d and 'orchestrated' in d:
            paired.append({'resume_id': rid, 'single_ndcg5': statistics.mean(d['single']),
                           'orchestrated_ndcg5': statistics.mean(d['orchestrated']),
                           'difference': statistics.mean(d['orchestrated']) - statistics.mean(d['single'])})
    return rows, paired


VARIANTS = {
    'full': {},
    'no_presort': {'presort': False},
    'single_ranker': {'ranking_agents': 1},
    'serial': {'max_workers': 1},
    'parsed_only': {'include_full_resume': False},
    'no_adjudication': {'max_adjudications': 0},
    'reranker_only': {'review_weight': 0.0},
}


def variant_config(config, variant):
    result = copy.deepcopy(config)
    pair_mode = result.get('orchestrator', {}).get('mode') == 'evidence_rerank'
    if pair_mode and variant in ('no_presort', 'parsed_only'):
        raise ValueError(variant + ' applies only to the historical listwise pipeline')
    if not pair_mode and variant in ('reranker_only', 'no_adjudication'):
        raise ValueError(variant + ' requires evidence_rerank mode')
    result['orchestrator'] = {**result.get('orchestrator', {}), **VARIANTS[variant]}
    if pair_mode and variant == 'single_ranker':
        result['orchestrator'].update(reviewer_count=1, max_adjudications=0)
    if variant == 'reranker_only':
        result['single_agent'] = {**result.get('single_agent', {}), 'review_weight': 0.0, 'reviews_enabled': False}
        result['orchestrator']['reviews_enabled'] = False
    return result


def paired_interval(reference, candidate, seed=585):
    """Bootstrap mean paired differences by resume, keeping repetitions together."""
    def grouped(runs):
        groups = defaultdict(list)
        for run in runs:
            groups[run['resume_id']].append(run['scores']['ndcg5'])
        return {rid: statistics.mean(values) for rid, values in groups.items()}
    a, b = grouped(reference), grouped(candidate)
    if set(a) != set(b) or not a:
        raise ValueError('Model comparisons require identical resume sets')
    differences = [b[rid] - a[rid] for rid in sorted(a)]
    if len(differences) < 2:
        return statistics.mean(differences), '', ''
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
    return statistics.mean(differences), means[49], means[1949]


def benchmark_rows(experiments, split):
    """Compare like-for-like runs; failures remain zero rather than disappearing."""
    rows, references = [], {}
    expected = expected_order = None
    for name, config, runs in experiments:
        selected = [r for r in runs if r['split'] == split]
        keys = {(r['resume_id'], r['repetition'], r['architecture']) for r in selected}
        if expected is None:
            expected = keys
            expected_order = {(r['resume_id'], r['repetition'], r['architecture']): r['job_order'] for r in selected}
        if not keys or keys != expected or len(keys) != len(selected):
            raise ValueError('Model comparisons require identical runs, architectures and repetitions')
        if expected_order != {(r['resume_id'], r['repetition'], r['architecture']): r['job_order'] for r in selected}:
            raise ValueError('Model comparisons require identical candidate shuffles')
        summaries, _ = summarize(selected, split=split)
        for summary in summaries:
            arch = summary['architecture']
            group = [r for r in selected if r['architecture'] == arch]
            references.setdefault(arch, (name, group))
            reference_name, reference = references[arch]
            delta, low, high = paired_interval(reference, group, config['seed'])
            rows.append({'experiment': name, 'base_model': config['model'], 'split': split,
                         **summary, 'reference': reference_name, 'paired_ndcg5_delta': delta,
                         'delta_ci95_low': low, 'delta_ci95_high': high})
    return rows


def cmd_benchmark(args):
    """Run paired model/pipeline variants; only development data selects a winner."""
    pools = select_pools(load_pools(), args.split, getattr(args, 'eval_cohort', 'all'))
    names = [p.stem for p in args.configs]
    if len(set(names)) != len(names):
        raise ValueError('Config filenames must have distinct stems')
    experiments = []
    for path in args.configs:
        base = json.loads(path.read_text(encoding='utf-8'))
        for variant in args.variants:
            name = path.stem + '__' + variant
            config = variant_config(base, variant)
            directory = args.output / name
            print(name, flush=True)
            run_pools(pools, config, args.architectures, args.repetitions, directory,
                      execute=args.execute, resume_run=args.resume)
            if args.execute:
                runs = [json.loads(line) for line in (directory / 'runs.jsonl').read_text(encoding='utf-8').splitlines()]
                experiments.append((name, config, runs))
    if not args.execute:
        return
    rows = benchmark_rows(experiments, args.split)
    write_csv(args.output / 'model_comparison.csv', rows)
    report = {'split': args.split, 'selection': {},
              'note': 'Development selection is provisional; freeze config and prompts before held-out evaluation.'}
    if args.split == 'dev':
        for arch in sorted({row['architecture'] for row in rows}):
            candidates = [row for row in rows if row['architecture'] == arch and row['failure_rate'] < 1]
            if not candidates:
                continue
            best = min(candidates,
                       key=lambda row: (-row['ndcg5'], row['failure_rate'], row['median_seconds'], row['experiment']))
            report['selection'][arch] = best['experiment']
    else:
        report['note'] = 'Held-out comparison only; no model selected from evaluation labels.'
    (args.output / 'selection.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for name, config, runs in experiments:
        target = config.get('evaluation', {}).get('target_ndcg5', .8)
        (args.output / name / 'target_report.json').write_text(
            json.dumps(target_report(runs, split=args.split, target=target), indent=2) + '\n', encoding='utf-8')
    print(json.dumps(rows, indent=2))


def mean_interval(values, seed=585):
    if len(values) < 2:
        return ['', '']
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [means[49], means[1949]]


def target_report(runs, split='eval', target=.8):
    """Describe targets and paired evidence; never assume the requested winner."""
    selected = [r for r in runs if r['split'] == split]
    report = {'split': split, 'target_ndcg5': target, 'architectures': {},
              'orchestrator_advantage': 'not_established',
              'note': 'nDCG is ranking quality, not classification accuracy. Development results are exploratory.'}
    cohorts = sorted({r.get('evaluation_cohort', 'historical') for r in selected})
    report['evaluation_cohorts'] = cohorts if split == 'eval' else []
    for arch in sorted({r['architecture'] for r in selected}):
        group = [r for r in selected if r['architecture'] == arch]
        by_resume = defaultdict(list)
        for r in group:
            by_resume[r['resume_id']].append(r['scores']['ndcg5'])
        values = [statistics.mean(scores) for scores in by_resume.values()]
        mean = statistics.mean(values)
        interval = mean_interval(values)
        report['architectures'][arch] = {'resumes': len(values), 'runs': len(group), 'ndcg5': mean,
            'ci95': interval, 'target_met_by_point_estimate': mean >= target,
            'target_supported_by_interval': interval[0] != '' and interval[0] >= target,
            'failed_runs': sum(r['status'] != 'ok' for r in group)}
        reviews = [review for r in group for items in r.get('diagnostics', {}).get('pair_reviews', {}).values() for review in items.values()]
        report['architectures'][arch].update(review_assessments=len(reviews),
            corrected_reviews=sum(bool(r.get('validation_notes')) for r in reviews),
            unknown_reviews=sum(r['fit'] == 'unknown' for r in reviews))
    single = [r for r in selected if r['architecture'] == 'single']
    multi = [r for r in selected if r['architecture'] == 'orchestrated']
    key = lambda r: (r['resume_id'], r['repetition'])
    if single and multi and {key(r) for r in single} == {key(r) for r in multi}:
        if len({key(r) for r in single}) != len(single) or len({key(r) for r in multi}) != len(multi):
            raise ValueError('Duplicate architecture/repetition records cannot support a paired claim')
        if {key(r): r['job_order'] for r in single} != {key(r): r['job_order'] for r in multi}:
            raise ValueError('Architecture comparison requires identical candidate orders')
        delta, low, high = paired_interval(single, multi)
        report['paired_ndcg5_delta'] = delta
        report['paired_ci95'] = [low, high]
        # More accurate on this workload does not establish broader robustness.
        if (split == 'eval' and cohorts == ['prospective'] and
                len({r['resume_id'] for r in single}) >= 10 and low != '' and low > 0):
            report['orchestrator_advantage'] = 'supported_on_this_evaluation_workload'
        if split == 'eval' and cohorts != ['prospective']:
            report['note'] += ' Historical or mixed evaluation cohorts are regression checks, not fresh generalization evidence.'
        report['reliability'] = {arch: sum(r['status'] != 'ok' for r in group) / len(group)
                                 for arch, group in (('single', single), ('orchestrated', multi))}
    return report


def cmd_calibrate(args):
    """Tune review fusion on recorded dev predictions with no additional model calls."""
    if args.output.exists():
        raise ValueError('Calibration output exists; choose a new config filename')
    if args.min_resumes < 2:
        raise ValueError('Calibration requires at least two independent development resumes')
    runs = [json.loads(line) for line in (args.directory / 'runs.jsonl').read_text(encoding='utf-8').splitlines()]
    if not runs or any(r['split'] != 'dev' for r in runs):
        raise ValueError('Calibration accepts development-only runs, never evaluation labels')
    if len({r['resume_id'] for r in runs}) < args.min_resumes:
        raise ValueError('Not enough independent development resumes for calibration')
    if any(r['status'] != 'ok' or 'fusion' not in r['diagnostics'] for r in runs):
        raise ValueError('Calibration requires complete successful pair-review runs; failures must be fixed and disclosed')
    workload = load_pools()
    pools = {p['resume_id']: p for p in workload}
    manifest = json.loads((args.directory / 'manifest.json').read_text(encoding='utf-8'))
    ids = {r['resume_id'] for r in runs}
    expected_keys = {(rid, rep, arch) for rid in ids for rep in range(manifest['repetitions'])
                     for arch in manifest['architectures']}
    actual_keys = {(r['resume_id'], r['repetition'], r['architecture']) for r in runs}
    if actual_keys != expected_keys or len(actual_keys) != len(runs):
        raise ValueError('Calibration requires the complete scheduled runs for every architecture and repetition')
    if digest([p for p in workload if p['resume_id'] in ids]) != manifest['workload_sha256']:
        raise ValueError('Calibration workload is incomplete or changed from the recorded experiment')
    for run in runs:
        pool = pools[run['resume_id']]
        if pool['split'] != 'dev':
            raise ValueError('Development membership changed')
        jobs = [{'job_id': j['job_id'], 'description': clean(j['description'])} for j in pool['pool']]
        expected = digest({'resume': clean(pool['resume']), 'preferences': {}, 'jobs': sorted(jobs, key=lambda j: j['job_id'])})
        if run['diagnostics']['reranker']['input_sha256'] != expected:
            raise ValueError('Calibration inputs differ from the recorded model predictions')
    config = json.loads((args.directory / 'config.json').read_text(encoding='utf-8'))
    history = {}
    for arch in sorted({r['architecture'] for r in runs}):
        group = [r for r in runs if r['architecture'] == arch]
        candidates = []
        for weight in (0.0, .1, .25, .4, .6):
            by_resume = defaultdict(list)
            for r in group:
                diag = r['diagnostics']
                rows = fused_rows(diag['reranker']['scores'], diag['pair_reviews'], weight, diag['fusion']['min_votes'],
                                  diag['fusion'].get('score_normalization', 'probability'))
                prediction = {'status': 'ok', 'output': {'matches': [{'job_id': row['job_id']} for row in rows[:5]]}}
                by_resume[r['resume_id']].append(score(prediction, pools[r['resume_id']]['pool'])['ndcg5'])
            candidates.append({'review_weight': weight, 'dev_ndcg5': statistics.mean(
                statistics.mean(values) for values in by_resume.values())})
        # Exact ties favor the simplest (smallest) adjustment for BOTH systems.
        best = min(candidates, key=lambda row: (-row['dev_ndcg5'], row['review_weight']))
        section = 'single_agent' if arch == 'single' else 'orchestrator'
        config.setdefault(section, {})['review_weight'] = best['review_weight']
        history[arch] = candidates
    config['calibration'] = {'source_runs_sha256': digest(runs), 'split': 'dev',
                             'resumes': sorted({r['resume_id'] for r in runs}), 'grid': history,
                             'resume_sha256': sorted({digest(clean(pools[r['resume_id']]['resume'])) for r in runs}),
                             'note': 'Development fit only; fresh inference and held-out evaluation are required.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(config['calibration'], indent=2))


def by_pool_size(runs, edges=(12, 16), split='eval'):
    """nDCG@5 and time per architecture for small, medium and large pools (a stand-in for workload size)."""
    def bucket(n):
        return f'<= {edges[0]} jobs' if n <= edges[0] else (f'{edges[0] + 1}-{edges[1]} jobs' if n <= edges[1] else f'> {edges[1]} jobs')
    groups = defaultdict(list)
    for r in runs:
        if r['split'] == split:
            groups[(bucket(r['size']), r['architecture'])].append(r)
    return [{'pool_size': b, 'architecture': a, 'runs': len(g),
             'ndcg5': statistics.mean(r['scores']['ndcg5'] for r in g),
             'median_seconds': statistics.median(r['seconds'] for r in g)}
            for (b, a), g in sorted(groups.items())]


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def cmd_summarize(args):
    runs = [json.loads(line) for line in (args.directory / 'runs.jsonl').read_text(encoding='utf-8').splitlines()]
    rows, paired = summarize(runs, split=args.split)
    write_csv(args.directory / 'comparison.csv', rows)
    write_csv(args.directory / 'paired_resumes.csv', paired)
    sizes = by_pool_size(runs, split=args.split)
    write_csv(args.directory / 'by_pool_size.csv', sizes)
    config = json.loads((args.directory / 'config.json').read_text(encoding='utf-8')) if (args.directory / 'config.json').exists() else {}
    (args.directory / 'target_report.json').write_text(json.dumps(
        target_report(runs, split=args.split, target=config.get('evaluation', {}).get('target_ndcg5', .8)), indent=2) + '\n', encoding='utf-8')
    print(json.dumps(rows, indent=2))
    for row in sizes:
        print(row)
    if paired:
        diffs = [p['difference'] for p in paired]
        wins = sum(d > 0 for d in diffs)
        losses = sum(d < 0 for d in diffs)
        print(f'paired nDCG@5 (orchestrated minus single) over {len(diffs)} resumes: mean {statistics.mean(diffs):+.3f}, '
              f'orchestrated better on {wins}, worse on {losses}')


def training_pairs(rows, pools):
    """Consistently labeled pairs for resumes that appear in NO dev or eval pool."""
    reserved = {clean(p['resume']) for p in pools}
    labels = {}
    for r in rows:
        resume = clean(structure(r['resume_text']))
        if resume not in reserved:
            labels.setdefault((resume, clean(structure(r['job_description_text']))), set()).add(GAIN[r['label'].strip().lower()])
    by_resume = defaultdict(dict)
    for (resume, job), seen in labels.items():
        if len(seen) == 1:
            by_resume[resume][job] = next(iter(seen))
    return dict(by_resume)


def scorer_cross_validation(by_resume, folds=5, seed=585):
    """Refit on four fifths of the training resumes and rank pools for the rest."""
    from shared.trained_scorer import HistoryScorer, fit
    order = sorted(by_resume)
    random.Random(seed).shuffle(order)
    names = {0: 'No Fit', 1: 'Potential Fit', 2: 'Good Fit'}
    values = []
    for fold in range(folds):
        held = set(order[fold::folds])
        scorer = HistoryScorer(fit({r: jobs for r, jobs in by_resume.items() if r not in held}, seed))
        rng = random.Random(seed + fold)
        for resume in sorted(held):
            jobs = sorted(by_resume[resume])
            rng.shuffle(jobs)
            jobs = jobs[:20]
            # Same eligibility rule as the evaluation pools.
            if len(jobs) < 8 or sum(by_resume[resume][j] > 0 for j in jobs) < 2:
                continue
            pool = [{'job_id': f'J{i:02}', 'description': job, 'label': names[by_resume[resume][job]]}
                    for i, job in enumerate(jobs)]
            ranked = sorted(scorer.score(resume, {}, pool), key=lambda row: (-row['score'], row['job_id']))
            run = {'status': 'ok', 'output': {'matches': [{'job_id': row['job_id']} for row in ranked[:5]]}}
            values.append(score(run, pool)['ndcg5'])
        print(f'cross-validation fold {fold + 1}/{folds} done', flush=True)
    return {'pools': len(values), 'ndcg5': statistics.mean(values), 'ci95': mean_interval(values, seed), 'folds': folds}


def cmd_train_scorer(args):
    """Fit the trained pair scorer on labeled rjdfit rows outside every dev/eval pool."""
    from shared.trained_scorer import fit
    if args.output.exists():
        raise ValueError('Scorer output exists; choose a new filename so earlier runs stay reproducible')
    pools = load_pools()
    by_resume = training_pairs(read_rows(args.inputs), pools)
    reserved = {digest(clean(p['resume'])) for p in pools}
    if any(digest(resume) in reserved for resume in by_resume):
        raise ValueError('Training resumes overlap dev/eval pools')
    artifact = fit(by_resume, args.seed)
    artifact['training'].update(excluded_pool_resumes=len(pools), workload_sha256=digest(pools),
        note='Fitted to rjdfit labels. History features exist only for postings seen in training.')
    if not args.skip_cv:
        artifact['training']['cross_validation'] = scorer_cross_validation(by_resume, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact), encoding='utf-8')
    print(json.dumps(artifact['training'], indent=2))
    print(json.dumps({name: dict(zip(artifact['features'], (round(w, 3) for w in head['weights'])))
                      for name, head in artifact['heads'].items()}, indent=2))


def select_pools(pools, split, eval_cohort='all'):
    """Distinguish previously analyzed evaluation resumes from a reserved new cohort."""
    return [p for p in pools if split in ('all', p['split']) and
            (p['split'] != 'eval' or eval_cohort == 'all' or
             p.get('evaluation_cohort', 'historical') == eval_cohort)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('download')
    b = sub.add_parser('build')
    b.add_argument('inputs', nargs='*', type=Path, default=[DATA / 'rjdfit_train.csv', DATA / 'rjdfit_test.csv'])
    b.add_argument('--resumes', type=int, default=30)
    b.add_argument('--min-pool', type=int, default=8)
    b.add_argument('--max-pool', type=int, default=20)
    b.add_argument('--min-relevant', type=int, default=2)
    b.add_argument('--seed', type=int, default=585)
    b.add_argument('--extra-dev', type=int, default=0, help='Append new development resumes without moving the original held-out resumes')
    b.add_argument('--extra-eval', type=int, default=0, help='Reserve additional uninspected evaluation resumes after the appended dev resumes')
    r = sub.add_parser('run')
    r.add_argument('--config', type=Path, default=ROOT / 'shared/experiment.json')
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--architectures', choices=['single', 'orchestrated', 'both'], default='both')
    r.add_argument('--repetitions', type=int, default=1)
    r.add_argument('--split', choices=['dev', 'eval', 'all'], default='all')
    r.add_argument('--eval-cohort', choices=['all', 'historical', 'prospective'], default='all')
    r.add_argument('--execute', action='store_true')
    r.add_argument('--resume', action='store_true')
    s = sub.add_parser('summarize')
    s.add_argument('directory', type=Path)
    s.add_argument('--split', choices=['dev', 'eval'], default='eval')
    c = sub.add_parser('calibrate', help='Choose fusion weights using recorded development-only pair reviews')
    c.add_argument('directory', type=Path)
    c.add_argument('--output', type=Path, required=True)
    c.add_argument('--min-resumes', type=int, default=5)
    m = sub.add_parser('benchmark', help='Paired model and ablation comparison; dev selects, eval reports only')
    m.add_argument('--configs', nargs='+', type=Path, required=True)
    m.add_argument('--output', type=Path, required=True)
    m.add_argument('--architectures', choices=['single', 'orchestrated', 'both'], default='orchestrated')
    m.add_argument('--variants', nargs='+', choices=sorted(VARIANTS), default=['full'])
    m.add_argument('--repetitions', type=int, default=3)
    m.add_argument('--split', choices=['dev', 'eval'], default='dev')
    m.add_argument('--eval-cohort', choices=['all', 'historical', 'prospective'], default='all')
    m.add_argument('--execute', action='store_true')
    m.add_argument('--resume', action='store_true')
    t = sub.add_parser('train-scorer', help='Fit the trained pair scorer on resumes outside every dev/eval pool')
    t.add_argument('inputs', nargs='*', type=Path, default=[DATA / 'rjdfit_train.csv', DATA / 'rjdfit_test.csv'])
    t.add_argument('--output', type=Path, default=ROOT / 'data/scorer/model.json')
    t.add_argument('--seed', type=int, default=585)
    t.add_argument('--skip-cv', action='store_true', help='Skip the resume-grouped cross-validation estimate')
    args = parser.parse_args()
    if args.command == 'train-scorer':
        cmd_train_scorer(args)
    elif args.command == 'download':
        cmd_download(args)
    elif args.command == 'build':
        cmd_build(args)
    elif args.command == 'summarize':
        cmd_summarize(args)
    elif args.command == 'benchmark':
        cmd_benchmark(args)
    elif args.command == 'calibrate':
        cmd_calibrate(args)
    else:
        pools = select_pools(load_pools(), args.split, args.eval_cohort)
        config = json.loads(args.config.read_text(encoding='utf-8'))
        run_pools(pools, config, args.architectures, args.repetitions, args.output,
                  execute=args.execute, resume_run=args.resume)


if __name__ == '__main__':
    main()
