"""Offline regressions for retrieval ordering, agreement, parallelism and model selection."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import patch

from orchestrator import match
from orchestrator.consensus import ConsensusError, aggregate
from shared.common import Client, ROOT
from shared.presort import presort_jobs, tokens
from shared.rjdfit_eval import benchmark_rows, cmd_benchmark, run_pools, variant_config
from shared.test_rjdfit import build_pools, fake_rows, transport


def ballot(ids):
    return {'matches': [{'job_id': jid, 'explanation': 'Demonstrated Python; degree unknown.'} for jid in ids]}


def response(value):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 20}}


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'shared/accuracy_4b_experiment.json').read_text())
        self.jobs = [{'job_id': f'J{i:03}', 'description': 'Python data pipelines.'} for i in range(1, 16)]
        self.ids = [j['job_id'] for j in self.jobs]
        self.requirements = {'jobs': [{ 'job_id': j['job_id'], 'required': ['Python data pipelines.'],
                                      'preferred': [], 'constraints': []} for j in self.jobs]}

    def test_presort_retains_jobs_and_is_label_blind_and_stable(self):
        jobs = [{'job_id': 'A', 'description': 'Accounting, tax and audit.'},
                {'job_id': 'B', 'description': 'Python developer building data pipelines.'},
                {'job_id': 'C', 'description': 'Python developer building data pipelines.'}]
        ordered, scores = presort_jobs('Built Python data pipelines', jobs)
        self.assertEqual([j['job_id'] for j in ordered], ['B', 'C', 'A'])
        self.assertEqual(ordered, presort_jobs('Built Python data pipelines', jobs[::-1])[0])
        self.assertEqual({j['job_id'] for j in ordered}, {'A', 'B', 'C'})
        self.assertEqual(scores, presort_jobs('Built Python data pipelines',
                         [{**j, 'label': 'Good Fit'} for j in jobs])[1])
        self.assertEqual(presort_jobs('???', jobs)[0], jobs)
        self.assertEqual(presort_jobs('', []), ([], {}))
        self.assertEqual(tokens('C++ C# .NET JavaScript JS'), ['c++', 'c#', '.net', 'javascript', 'javascript'])

    def test_majority_excludes_single_agent_outlier_and_is_deterministic(self):
        ballots = [ballot(self.ids[:5]), ballot(self.ids[:5]), ballot(self.ids[5:10])]
        result, support = aggregate(ballots, self.jobs)
        self.assertEqual(result, ballots[0])
        self.assertEqual(support[self.ids[5]], 1)
        self.assertEqual(result, aggregate(ballots[::-1], self.jobs)[0])
        self.assertIsNone(aggregate(ballots, self.jobs, min_votes=3)[0])

    def test_parallel_stages_and_independent_rankers(self):
        extraction_barrier, ranking_barrier = Barrier(2), Barrier(3)
        payloads, lock = [], Lock()
        def concurrent_transport(payload):
            data = json.loads(payload['messages'][1]['content'])
            name = payload['response_format']['json_schema']['name']
            if name in ('resume', 'requirements'):
                extraction_barrier.wait(timeout=3)
            else:
                with lock:
                    payloads.append(data)
                ranking_barrier.wait(timeout=3)
                return response(ballot(self.ids[:5]))
            return transport(payload)
        client = Client(self.config, concurrent_transport)
        self.assertEqual(match(client, 'Python data pipelines.', {}, self.jobs), ballot(self.ids[:5]))
        self.assertEqual(len(client.calls), 5)
        self.assertEqual({c['worker'] for c in client.calls},
                         {'resume', 'requirements', 'rank_skills', 'rank_constraints', 'rank_overall'})
        for data in payloads:
            self.assertEqual(data['resume'], 'Python data pipelines.')
            self.assertNotIn('previous_ballots', data)
            self.assertEqual({j['job_id'] for j in data['jobs']}, set(self.ids))
        self.assertEqual(len({tuple(j['job_id'] for j in d['jobs']) for d in payloads}), 3)
        self.assertTrue(client.diagnostics['consensus'][0]['accepted'])

    def test_disagreement_reconciles_once_and_never_falls_back(self):
        for converge in (False, True):
            def disagree(payload):
                name = payload['response_format']['json_schema']['name']
                data = json.loads(payload['messages'][1]['content'])
                if not name.startswith('rank_'):
                    return transport(payload)
                if data['consensus_round'] == 2:
                    self.assertEqual(set(data['previous_ballots']), {'skills', 'constraints', 'overall'})
                    if converge:
                        return response(ballot(self.ids[:5]))
                offset = {'rank_skills': 0, 'rank_constraints': 5, 'rank_overall': 10}[name]
                return response(ballot(self.ids[offset:offset + 5]))
            client = Client(self.config, disagree)
            if converge:
                self.assertEqual(match(client, 'Python', {}, self.jobs), ballot(self.ids[:5]))
            else:
                with self.assertRaises(ConsensusError):
                    match(client, 'Python', {}, self.jobs)
            self.assertEqual(len(client.calls), 8)
            self.assertEqual(len(client.diagnostics['consensus']), 2)
            self.assertFalse(client.diagnostics['consensus'][0]['accepted'])
            self.assertEqual(client.diagnostics['consensus'][1]['accepted'], converge)

    def test_failed_parallel_calls_are_all_logged_before_return(self):
        def invalid(payload):
            if payload['response_format']['json_schema']['name'].startswith('rank_'):
                return response({'matches': []})
            return transport(payload)
        client = Client(self.config, invalid)
        with self.assertRaises(ValueError):
            match(client, 'Python', {}, self.jobs)
        self.assertEqual(len(client.calls), 8)  # extraction plus all three rankers' retries
        self.assertEqual(sum(c['status'] == 'failed' for c in client.calls), 6)
        self.assertTrue(all(c['usage'] is not None for c in client.calls))

    def test_worker_models_have_correct_prices_and_limits(self):
        config = copy.deepcopy(self.config)
        config['worker_overrides'] = {'rank': {'model': 'candidate-model',
            'output_limits': {'rank': 1234}, 'prices_per_million': {'input': 2, 'cached_input': 1, 'output': 4}}}
        payloads = []
        def capture(payload):
            payloads.append(payload)
            return response(ballot(self.ids[:5]))
        client = Client(config, capture)
        client.call('rank_skills', {'jobs': self.jobs})
        self.assertEqual(payloads[0]['model'], 'candidate-model')
        self.assertEqual(payloads[0]['max_completion_tokens'], 1234)
        self.assertAlmostEqual(client.calls[0]['cost_usd'], .00028)
        self.assertEqual(client.worker_config('resume')['model'], self.config['model'])
        del config['worker_overrides']['rank']['prices_per_million']
        with self.assertRaises(ValueError):
            Client(config).worker_config('rank_skills')

    def test_serial_and_parallel_produce_same_supported_order(self):
        results = []
        for workers in (1, 3):
            config = copy.deepcopy(self.config)
            config['orchestrator']['max_workers'] = workers
            def fixed(payload):
                if payload['response_format']['json_schema']['name'].startswith('rank_'):
                    return response(ballot(self.ids[:5]))
                return transport(payload)
            client = Client(config, fixed)
            results.append(match(client, 'Python', {}, self.jobs, requirements=self.requirements))
            self.assertEqual(len(client.calls), 4)
        self.assertEqual(results[0], results[1])

    def test_invalid_settings_and_duplicate_ids_fail_before_model_calls(self):
        for field, bad in (('max_workers', 0), ('ranking_agents', 2), ('min_votes', 1),
                           ('max_rounds', 3), ('presort', 'false')):
            config = copy.deepcopy(self.config)
            config['orchestrator'][field] = bad
            client = Client(config, transport)
            with self.assertRaises(ValueError):
                match(client, 'Python', {}, self.jobs)
            self.assertEqual(client.calls, [])
        with self.assertRaises(ValueError):
            match(Client(self.config, transport), 'Python', {}, [self.jobs[0]] * 5)

    def test_paired_benchmark_and_resume_integrity(self):
        pools = build_pools(fake_rows(), resumes=3, min_pool=8, max_pool=10)
        experiments = []
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('model_a', 'model_b'):
                config = {**self.config, 'model': name}
                directory = Path(tmp) / name
                run_pools(pools, config, 'both', 2, directory, transport=transport)
                runs = [json.loads(line) for line in (directory / 'runs.jsonl').read_text().splitlines()]
                self.assertTrue(all(r['status'] == 'ok' for r in runs))
                self.assertTrue(all('consensus' in r['diagnostics'] for r in runs if r['architecture'] == 'orchestrated'))
                experiments.append((name, config, runs))
            rows = benchmark_rows(experiments, 'dev')
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r['paired_ndcg5_delta'] == 0 for r in rows))
            self.assertTrue(all(r['delta_ci95_low'] == 0 for r in rows))
            with self.assertRaises(ValueError):
                run_pools(pools, {**config, 'temperature': .5}, 'both', 2, directory,
                          transport=transport, resume_run=True)
            with self.assertRaises(ValueError):
                benchmark_rows([experiments[0], ('bad', config, experiments[1][2][:-1])], 'eval')

    def test_benchmark_command_dry_run_and_heldout_selection(self):
        from argparse import Namespace
        pools = build_pools(fake_rows(), resumes=3, min_pool=8, max_pool=10)
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / 'candidate.json'
            config_path.write_text(json.dumps(self.config))
            args = Namespace(configs=[config_path], variants=['full', 'single_ranker'], split='dev',
                             repetitions=1, architectures='orchestrated', output=Path(tmp) / 'comparison',
                             execute=False, resume=False)
            with patch('shared.rjdfit_eval.load_pools', return_value=pools):
                cmd_benchmark(args)
                self.assertFalse(args.output.exists())
                args.execute = True
                with patch('shared.rjdfit_eval.Client', side_effect=lambda cfg, unused: Client(cfg, transport)):
                    cmd_benchmark(args)
                    selection = json.loads((args.output / 'selection.json').read_text())
                    self.assertIn('orchestrated', selection['selection'])
                    args.split = 'eval'
                    args.output = Path(tmp) / 'heldout'
                    cmd_benchmark(args)
                    self.assertEqual(json.loads((args.output / 'selection.json').read_text())['selection'], {})
        variant = variant_config(self.config, 'no_presort')
        self.assertFalse(variant['orchestrator']['presort'])
        self.assertTrue(self.config['orchestrator']['presort'])


if __name__ == '__main__':
    unittest.main()
