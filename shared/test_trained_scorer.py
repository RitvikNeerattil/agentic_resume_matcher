"""Offline checks for the trained history scorer. No dataset or model download is needed."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from shared.common import Client
from shared.reranker import score_jobs
from shared.trained_scorer import HistoryScorer, fit, fit_logistic, probability, text_key

NURSE = 'Registered nurse with hospital patient care, medication charting and triage experience in ward {}'
CODER = 'Software developer building python services, database queries and web interfaces for team {}'
JOBS = {
    'nurse_a': 'Hospital seeks registered nurse for patient care, triage and medication rounds',
    'nurse_b': 'Clinic nurse position covering patient charting, medication and ward care',
    'code_a': 'Backend developer needed for python services, database design and web software',
    'code_b': 'Software engineer to build web interfaces, python tools and database queries',
}


def dataset():
    data = {}
    for n in range(8):
        data[NURSE.format(n)] = {JOBS['nurse_a']: 2, JOBS['nurse_b']: 1 + n % 2, JOBS['code_a']: 0, JOBS['code_b']: 0}
        data[CODER.format(n)] = {JOBS['nurse_a']: 0, JOBS['nurse_b']: 0, JOBS['code_a']: 2, JOBS['code_b']: 1 + n % 2}
    return data


def pool(extra=None):
    jobs = [{'job_id': name, 'description': text} for name, text in JOBS.items()]
    return jobs + ([extra] if extra else [])


class TrainedScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = fit(dataset(), seed=1, folds=4)
        cls.scorer = HistoryScorer(cls.artifact)

    def test_ranks_by_history_of_similar_resumes(self):
        rows = {r['job_id']: r for r in self.scorer.score(NURSE.format('new'), {}, pool())}
        self.assertEqual(set(rows), set(JOBS))
        self.assertTrue(all(0 <= r['score'] <= 1 for r in rows.values()))
        self.assertGreater(rows['nurse_a']['score'], rows['code_a']['score'])
        self.assertGreater(rows['nurse_b']['score'], rows['code_b']['score'])
        self.assertEqual(rows['nurse_a']['history_count'], 16)

    def test_training_resume_cannot_read_its_own_labels(self):
        resume = NURSE.format(3)
        index = self.artifact['resume_keys'].index(text_key(resume))
        flipped = copy.deepcopy(self.artifact)
        for rows in flipped['history'].values():
            for i, (who, gain) in enumerate(rows):
                if who == index:
                    rows[i] = (who, 2 - gain)
        before = self.scorer.score(resume, {}, pool())
        after = HistoryScorer(flipped).score(resume, {}, pool())
        self.assertEqual(before, after)
        self.assertEqual(before[0]['history_count'], 15)

    def test_unseen_posting_falls_back_to_text(self):
        unseen = {'job_id': 'new', 'title': 'Nurse', 'description': 'Night shift nurse for patient triage and medication care'}
        rows = {r['job_id']: r for r in self.scorer.score(NURSE.format('new'), {}, pool(unseen))}
        self.assertEqual(rows['new']['history_count'], 0)
        self.assertTrue(0 <= rows['new']['score'] <= 1)

    def test_whitespace_and_case_do_not_hide_a_known_posting(self):
        job = {'job_id': 'x', 'description': JOBS['nurse_a'].upper().replace(' ', '  \n')}
        self.assertEqual(self.scorer.score(NURSE.format('new'), {}, [job])[0]['history_count'], 16)

    def test_rejects_artifact_from_other_code_version(self):
        with self.assertRaises(ValueError):
            HistoryScorer({**self.artifact, 'version': 0})

    def test_logistic_separates_simple_data(self):
        head = fit_logistic([[0.0], [0.1], [0.9], [1.0]] * 5, [0.0, 0.0, 1.0, 1.0] * 5)
        self.assertLess(probability(head, [0.0]), .5)
        self.assertGreater(probability(head, [1.0]), .5)

    def test_score_jobs_uses_trained_backend_and_logs_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.json'
            path.write_text(json.dumps(self.artifact), encoding='utf-8')
            client = Client({'reranker': {'enabled': True, 'backend': 'trained', 'model_path': str(path)}})
            rows = score_jobs(client, NURSE.format('new'), {}, pool())
        self.assertEqual(len(rows), 4)
        self.assertEqual(client.diagnostics['reranker']['backend'], 'trained')
        self.assertEqual(client.calls[0]['model'], 'trained-history-scorer')
        self.assertEqual(client.calls[0]['status'], 'ok')
        self.assertEqual(len(client.calls[0]['revision']), 64)

    def test_unknown_backend_is_rejected(self):
        client = Client({'reranker': {'enabled': True, 'backend': 'other'}})
        with self.assertRaises(ValueError):
            score_jobs(client, NURSE.format('new'), {}, pool())


if __name__ == '__main__':
    unittest.main()
