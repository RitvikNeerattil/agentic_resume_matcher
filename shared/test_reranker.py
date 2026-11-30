"""Offline pair-scoring/review regressions. Synthetic outputs are not accuracy evidence."""
import copy
import json
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import patch

from orchestrator import match
from shared.assessment import finish, fused_rows, review_signal, shorten, source_data, validate_review
from shared.common import Client, ROOT, digest
from shared.reranker import pair_texts, score_jobs, token_windows, validate_scores
from shared.rjdfit_eval import (build_pools, cmd_build, cmd_calibrate, run_pools, score,
                                select_pools, target_report, variant_config)
from shared.test_rjdfit import fake_rows, transport as old_transport
from single_agent import match as single_match


def response(value):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 30}}


def finding(fit='good'):
    status = {'good': 'supported', 'potential': 'supported', 'poor': 'contradicted', 'unknown': 'unknown'}[fit]
    return {'fit': fit, 'explanation': 'Python tasks are demonstrated; degree unknown.',
            'findings': [{'criterion': 'Core task evidence', 'status': status,
                          'resume_ids': [] if fit == 'unknown' else ['L001'], 'job_ids': ['E001']}]}


def transport(payload):
    name = payload['response_format']['json_schema']['name']
    return response(finding()) if name.startswith('review_') else old_transport(payload)


def fake_reranker(resume, preferences, jobs):
    return [{'job_id': job['job_id'], 'score': .95 - i * .04, 'input_tokens': 20, 'windows': 1}
            for i, job in enumerate(sorted(jobs, key=lambda job: job['job_id']))]


class PairReviewTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'shared/reranker_4b_experiment.json').read_text())
        self.jobs = [{'job_id': f'J{i:03}', 'description': 'Python data pipelines.\nDegree required.'}
                     for i in range(1, 7)]

    def test_reranker_coverage_validation_and_source_windows(self):
        scores = fake_reranker('Python', {}, self.jobs)
        self.assertEqual(validate_scores(scores, self.jobs), scores)
        for bad in (scores[:-1], [scores[0]] * 6, [{**scores[0], 'score': math.nan}] + scores[1:],
                    [{**scores[0], 'score': True}] + scores[1:],
                    [{**scores[0], 'job_id': 'OTHER'}] + scores[1:]):
            with self.assertRaises(ValueError):
                validate_scores(bad, self.jobs)
        windows = token_windows(list(range(23)), 8, 2)
        self.assertEqual(set(t for window in windows for t in window), set(range(23)))
        self.assertEqual(windows[0][-2:], windows[1][:2])
        self.assertEqual(windows[-1][-1], 22)
        with self.assertRaises(ValueError):
            token_windows([1], 2, 2)

    def test_input_direction_changes_only_the_shared_scorer_texts(self):
        query, document = pair_texts('RESUME', {'remote': True}, self.jobs[0])
        self.assertIn(self.jobs[0]['description'], query)
        self.assertIn("'remote': True", query)
        self.assertEqual(document, 'RESUME')
        query, document = pair_texts('RESUME', {}, self.jobs[0], 'resume')
        self.assertEqual(query, '\nRESUME\nCandidate preferences: {}')
        self.assertEqual(document, self.jobs[0]['description'])
        with self.assertRaises(ValueError):
            pair_texts('RESUME', {}, self.jobs[0], 'invalid')

    def test_pair_citations_restore_exact_sources_and_reject_invented_conflicts(self):
        data = source_data('Built Python pipelines.\nBS Computer Science.', {}, self.jobs[0])
        output = validate_review(finding(), data)
        self.assertEqual(output['findings'][0]['resume_quotes'], ['Built Python pipelines.'])
        self.assertEqual(output['findings'][0]['job_quotes'], ['Python data pipelines.'])
        for field, invalid in (('resume_ids', ['L999']), ('job_ids', ['E999']), ('job_ids', [])):
            bad = finding('poor')
            bad['findings'][0][field] = invalid
            with self.assertRaises(ValueError):
                validate_review(bad, data)
        unsupported = finding('poor')
        unsupported['findings'][0]['resume_ids'] = []
        corrected = validate_review(unsupported, data)
        self.assertEqual(corrected['fit'], 'unknown')
        self.assertEqual(corrected['findings'][0]['status'], 'unknown')
        self.assertTrue(corrected['validation_notes'])
        self.assertIsNone(review_signal({'overall': corrected}, 1))
        unknown = validate_review(finding('unknown'), data)
        self.assertEqual(unknown['findings'][0]['resume_quotes'], [])
        bad = finding('good')
        bad['findings'][0]['status'] = 'unknown'
        self.assertEqual(validate_review(bad, data)['fit'], 'unknown')

    def test_no_score_peer_rank_or_label_exposure_and_actual_parallel_reviews(self):
        barrier, lock, payloads = Barrier(3), Lock(), []
        def parallel_transport(payload):
            worker = payload['response_format']['json_schema']['name']
            self.assertNotIn('SECRET', payload['messages'][1]['content'])
            if worker.startswith('review_'):
                data = json.loads(payload['messages'][1]['content'])
                with lock:
                    payloads.append(data)
                if data['job']['job_id'] == 'J001':
                    barrier.wait(timeout=3)
                return response(finding())
            return old_transport(payload)
        def label_blind(resume, preferences, jobs):
            self.assertTrue(all(set(job) <= {'job_id', 'description', 'title'} for job in jobs))
            return fake_reranker(resume, preferences, jobs)
        client = Client(self.config, parallel_transport, label_blind)
        result = match(client, 'Built Python pipelines.', {}, [{**j, 'label': 'SECRET'} for j in self.jobs])
        self.assertEqual(len(result['matches']), 5)
        self.assertEqual(len(payloads), 18)
        self.assertEqual(len(client.calls), 21)  # reranker + two extractors + 3 reviews per job
        for data in payloads:
            text = json.dumps(data)
            for forbidden in ('SECRET', 'reranker_score', 'final_score', 'previous_ballots', 'peer', 'label'):
                self.assertNotIn(forbidden, text)
            self.assertEqual(len(data['job']['description_lines']), 2)
        self.assertEqual(set(client.diagnostics['pair_reviews']['J001']), {'skills', 'requirements', 'evidence'})

    def test_single_pipeline_uses_identical_backbone_and_one_reviewer_per_pair(self):
        inputs = []
        def capture(resume, preferences, jobs):
            inputs.append((resume, preferences, jobs))
            return fake_reranker(resume, preferences, jobs)
        multi, single = Client(self.config, transport, capture), Client(self.config, transport, capture)
        multi_result = match(multi, 'Python', {}, self.jobs)
        single_result = single_match(single, 'Python', {}, self.jobs[::-1])
        self.assertEqual(inputs[0], inputs[1])
        self.assertEqual(multi_result, single_result)
        self.assertEqual(len(single.calls), 7)
        self.assertEqual({c['worker'] for c in single.calls}, {'reranker', 'review_overall'})
        self.assertEqual(multi.diagnostics['fusion']['review_weight'], single.diagnostics['fusion']['review_weight'])

    def test_unknown_abstains_minority_cannot_force_adjustment_and_ties_are_stable(self):
        scores = fake_reranker('Python', {}, self.jobs)
        reviews = {'skills': finding(), 'requirements': finding('unknown'), 'evidence': finding('unknown')}
        self.assertIsNone(review_signal(reviews, 2))
        reviews['requirements'] = finding('poor')
        self.assertIsNone(review_signal(reviews, 2))
        reviews['evidence'] = finding('poor')
        self.assertAlmostEqual(review_signal(reviews, 2), 1 / 3)
        fused = fused_rows(scores, {'J001': reviews}, .6, 2)
        self.assertNotEqual(fused[0]['job_id'], 'J001')
        for row in fused:
            if row['job_id'] != 'J001':
                self.assertEqual(row['final_score'], row['reranker_score'])
        tied = [{'job_id': j['job_id'], 'score': .5} for j in self.jobs[::-1]]
        self.assertEqual([row['job_id'] for row in fused_rows(tied, {}, 0, 2)], [j['job_id'] for j in self.jobs])

    def test_adjudicator_is_blind_and_bounded(self):
        audits = []
        def disputed(payload):
            worker = payload['response_format']['json_schema']['name']
            if worker.startswith('review_'):
                data = json.loads(payload['messages'][1]['content'])
                if worker == 'review_adjudicator':
                    audits.append(data)
                fit = 'poor' if worker == 'review_requirements' else 'good'
                return response(finding(fit))
            return old_transport(payload)
        client = Client(self.config, disputed, fake_reranker)
        match(client, 'Python', {}, self.jobs)
        self.assertEqual(len(audits), 2)
        for payload in audits:
            self.assertEqual(set(payload), {'resume_lines', 'preferences', 'job', 'resume_facts', 'selected_requirements'})
        self.assertTrue(client.diagnostics['adjudication']['blind'])

    def test_percentiles_put_uncalibrated_scores_on_a_shared_scale_without_changing_base_order(self):
        scores = [{'job_id': 'A', 'score': .000001}, {'job_id': 'B', 'score': .000002},
                  {'job_id': 'C', 'score': .000002}, {'job_id': 'D', 'score': .000003}]
        rows = fused_rows(scores, {}, .25, 2, 'percentile')
        self.assertEqual([r['job_id'] for r in rows], ['D', 'B', 'C', 'A'])
        self.assertEqual([r['normalized_score'] for r in rows], [1, .5, .5, 0])
        self.assertEqual([r['reranker_score'] for r in rows], [.000003, .000002, .000002, .000001])
        self.assertTrue(all(r['normalized_score'] == .5 for r in fused_rows(
            [{'job_id': job['job_id'], 'score': .1} for job in self.jobs], {}, 0, 2, 'percentile')))

    def test_parallel_failure_logs_all_attempts_and_never_silently_falls_back(self):
        def invalid(payload):
            worker = payload['response_format']['json_schema']['name']
            if worker.startswith('review_'):
                bad = finding()
                bad['findings'][0]['resume_ids'] = ['L999']
                return response(bad)
            return old_transport(payload)
        client = Client(self.config, invalid, fake_reranker)
        with self.assertRaises(ValueError):
            match(client, 'Python', {}, self.jobs)
        self.assertEqual(len(client.calls), 39)  # 3 setup + all 18 reviewers, each tried twice
        self.assertEqual(sum(c['status'] == 'failed' for c in client.calls), 36)
        self.assertTrue(all(c['cost_usd'] is not None for c in client.calls))

    def test_reranker_ablation_skips_llm_and_single_reviewer_ablation_is_real(self):
        config = variant_config(self.config, 'reranker_only')
        for matcher in (match, single_match):
            client = Client(config, lambda payload: self.fail('No LLM call expected'), fake_reranker)
            output = matcher(client, 'Python', {}, self.jobs)
            self.assertEqual(len(output['matches']), 5)
            self.assertEqual([c['worker'] for c in client.calls], ['reranker'])
        config = variant_config(self.config, 'single_ranker')
        client = Client(config, transport, fake_reranker)
        match(client, 'Python', {}, self.jobs)
        self.assertEqual(sum(c['worker'].startswith('review_') for c in client.calls), 6)
        self.assertEqual(client.diagnostics['fusion']['min_votes'], 1)
        with self.assertRaises(ValueError):
            variant_config(self.config, 'parsed_only')

    def test_reranker_failure_and_unknown_usage_remain_visible(self):
        def broken(*args):
            raise RuntimeError('Unavailable model')
        client = Client(self.config, transport, broken)
        with self.assertRaises(RuntimeError):
            score_jobs(client, 'Python', {}, self.jobs)
        self.assertEqual(client.calls[0]['status'], 'failed')
        self.assertIsNone(client.calls[0]['usage'])


class EvaluationIntegrityTests(unittest.TestCase):
    def test_invalid_ids_keep_their_discount_positions(self):
        pool = [{'job_id': 'A', 'label': 'good fit'}, {'job_id': 'B', 'label': 'no fit'}]
        run = {'status': 'ok', 'output': {'matches': [{'job_id': 'INVALID'}, {'job_id': 'A'}]}}
        result = score(run, pool)
        self.assertAlmostEqual(result['ndcg5'], 1 / math.log2(3))
        self.assertEqual(result['top1_relevant'], 0)

    def test_target_reports_never_manufacture_a_winner(self):
        def runs(split, single_score, multi_score, n=12):
            return [{'resume_id': f'P{i:02}', 'split': split, 'repetition': 0, 'architecture': arch,
                     'status': 'ok', 'scores': {'ndcg5': value}, 'job_order': ['J001', 'J002'],
                     'evaluation_cohort': 'prospective'}
                    for i in range(n) for arch, value in (('single', single_score), ('orchestrated', multi_score))]
        report = target_report(runs('eval', .9, .7))
        self.assertFalse(report['architectures']['orchestrated']['target_met_by_point_estimate'])
        self.assertEqual(report['orchestrator_advantage'], 'not_established')
        self.assertEqual(target_report(runs('dev', .1, 1), 'dev')['orchestrator_advantage'], 'not_established')
        self.assertEqual(target_report(runs('eval', .5, .9))['orchestrator_advantage'], 'supported_on_this_evaluation_workload')
        self.assertEqual(target_report(runs('eval', .5, .9, n=2))['orchestrator_advantage'], 'not_established')
        historical = runs('eval', .5, .9)
        for run in historical:
            run['evaluation_cohort'] = 'historical'
        self.assertEqual(target_report(historical)['orchestrator_advantage'], 'not_established')

    def test_prospective_evaluation_is_reserved_separately_from_dev_and_old_eval(self):
        args = Namespace(inputs=[], resumes=2, extra_dev=1, extra_eval=1,
                         min_pool=8, max_pool=10, min_relevant=2, seed=585)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pools.jsonl'
            with patch('shared.rjdfit_eval.read_rows', return_value=fake_rows()), patch('shared.rjdfit_eval.POOLS', path):
                cmd_build(args)
            pools = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([p['resume_id'] for p in select_pools(pools, 'dev')], ['P01', 'P02', 'P03'])
        prospective = select_pools(pools, 'eval', 'prospective')
        self.assertEqual([p['resume_id'] for p in prospective], ['P04'])
        self.assertEqual(prospective[0]['evaluation_cohort'], 'prospective')

    def test_extra_development_resumes_preserve_original_heldout_pools(self):
        args = Namespace(inputs=[], resumes=3, extra_dev=1, min_pool=8, max_pool=10, min_relevant=2, seed=585)
        original = build_pools(fake_rows(), resumes=3, min_pool=8, max_pool=10)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'pools.jsonl'
            with patch('shared.rjdfit_eval.read_rows', return_value=fake_rows()), patch('shared.rjdfit_eval.POOLS', output):
                cmd_build(args)
            pools = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(pools[:3], original)
            self.assertEqual(pools[3]['split'], 'dev')

    def test_calibration_uses_dev_only_and_equal_weight_grids(self):
        config = json.loads((ROOT / 'shared/reranker_4b_experiment.json').read_text())
        pools = build_pools(fake_rows(), resumes=2, min_pool=8, max_pool=10)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'run'
            factory = lambda cfg, unused: Client(cfg, transport, fake_reranker)
            with patch('shared.rjdfit_eval.Client', side_effect=factory):
                run_pools(pools, config, 'both', 1, directory)
            args = Namespace(directory=directory, output=Path(tmp) / 'tuned.json', min_resumes=2)
            with patch('shared.rjdfit_eval.load_pools', return_value=pools):
                cmd_calibrate(args)
            tuned = json.loads(args.output.read_text())
            grids = tuned['calibration']['grid']
            self.assertEqual([r['review_weight'] for r in grids['single']], [r['review_weight'] for r in grids['orchestrated']])
            self.assertEqual(tuned['calibration']['split'], 'dev')
            before = json.loads((directory / 'config.json').read_text())
            self.assertEqual(before, config)
            runs = [json.loads(line) for line in (directory / 'runs.jsonl').read_text().splitlines()]
            (directory / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in runs[:-1]))
            args.output = Path(tmp) / 'incomplete.json'
            with patch('shared.rjdfit_eval.load_pools', return_value=pools), self.assertRaises(ValueError):
                cmd_calibrate(args)
            self.assertFalse(args.output.exists())
            runs[0]['split'] = 'eval'
            (directory / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in runs))
            args.output = Path(tmp) / 'rejected.json'
            with self.assertRaises(ValueError):
                cmd_calibrate(args)
            self.assertFalse(args.output.exists())

    def test_calibration_overlap_is_blocked_before_inference(self):
        config = json.loads((ROOT / 'shared/reranker_4b_experiment.json').read_text())
        pools = build_pools(fake_rows(), resumes=3, min_pool=8, max_pool=10)
        config['calibration'] = {'resume_sha256': [digest(pools[-1]['resume'])]}
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            run_pools(pools, config, 'both', 1, Path(tmp) / 'blocked', execute=False)




class ShortenTest(unittest.TestCase):
    def test_short_text_is_unchanged(self):
        self.assertEqual(shorten('Good fit for Python work.'), 'Good fit for Python work.')

    def test_long_text_ends_on_a_full_sentence(self):
        text = 'Strong match in backend skills and testing. ' * 7 + 'Gap: the job requires two years of experience and more.'
        out = shorten(text)
        self.assertLessEqual(len(out), 300)
        self.assertTrue(out.endswith('testing.'))

    def test_long_sentence_is_cut_at_a_word_with_ellipsis(self):
        text = 'word ' * 100
        out = shorten(text)
        self.assertLessEqual(len(out), 300)
        self.assertTrue(out.endswith('word…'))


if __name__ == '__main__':
    unittest.main()
