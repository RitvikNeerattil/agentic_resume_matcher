"""Offline product integration tests, with real RQ serialization and extraction."""
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import fakeredis
from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from rq import Queue
from rq.serializers import JSONSerializer
from api.main import app, db
from api.catalog import catalog, validate_catalog
from api.documents import extract_resume
from api.matching import live_match
from api.schemas import Preferences
from api.settings import MAX_BODY, MAX_UPLOAD

SECRET = 'a' * 64
SESSION = 'b' * 64
AUTH = {'Authorization': 'Bearer ' + SECRET, 'X-Session-Token': SESSION}
RESUME = Path('web/public/sample-resume.txt').read_bytes()


class ProductTests(unittest.TestCase):
    def setUp(self):
        self.redis = fakeredis.FakeRedis()
        self.env = patch.dict(os.environ, {'API_SECRET': SECRET, 'MATCH_MODE': 'demo'})
        self.env.start()
        app.dependency_overrides[db] = lambda: self.redis
        self.q = Queue('matches', connection=self.redis, serializer=JSONSerializer, is_async=False)
        self.queue_patch = patch('api.settings.queue', return_value=self.q)
        self.queue_patch.start()
        self.task_patch = patch('api.tasks.connection', return_value=self.redis)
        self.task_patch.start()
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.task_patch.stop()
        self.queue_patch.stop()
        self.env.stop()

    def upload(self, **kwargs):
        return self.client.post('/matches', headers=AUTH,
                                files=kwargs.pop('files', {'resume': ('resume.txt', RESUME, 'text/plain')}), **kwargs)

    def test_complete_private_comparison_and_delete(self):
        created = self.upload()
        self.assertEqual(created.status_code, 202, created.text)
        scan_id = created.json()['id']
        result = self.client.get('/matches/' + scan_id, headers=AUTH)
        self.assertEqual(result.status_code, 200, result.text)
        result = result.json()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['mode'], 'demo')
        self.assertEqual(len(result['matches']), 5)
        self.assertEqual(len({r['job_id'] for r in result['matches']}), 5)
        self.assertEqual(result['matches'][0]['title'], 'Full Stack Engineer')
        self.assertIsNone(self.redis.get('payload:' + scan_id))
        other = {**AUTH, 'X-Session-Token': 'c' * 64}
        self.assertEqual(self.client.get('/matches/' + scan_id, headers=other).status_code, 404)
        self.assertEqual(self.client.delete('/matches/' + scan_id, headers=other).status_code, 404)
        self.assertEqual(self.client.delete('/matches/' + scan_id, headers=AUTH).status_code, 204)
        self.assertEqual(self.client.get('/matches/' + scan_id, headers=AUTH).status_code, 404)

    def test_authentication_and_catalog(self):
        self.assertEqual(self.client.get('/catalog').status_code, 401)
        self.assertEqual(self.client.get('/catalog', headers={'Authorization': 'Bearer ' + SECRET}).status_code, 401)
        response = self.client.get('/catalog', headers=AUTH)
        self.assertTrue(response.json()['example'])
        self.assertEqual(response.json()['count'], 12)
        self.assertEqual(self.client.get('/health').status_code, 200)

    def test_custom_jobs_and_preferences(self):
        jobs, _ = catalog()
        jobs = [{**j, 'company': 'My actual company'} for j in jobs[:5]]
        response = self.upload(files={'resume': ('resume.txt', RESUME), 'jobs_file': ('jobs.json', json.dumps(jobs))},
                               data={'preferences': json.dumps({'pipeline': 'single', 'work_type': 'Remote'})})
        self.assertEqual(response.status_code, 202, response.text)
        result = self.client.get('/matches/' + response.json()['id'], headers=AUTH).json()
        self.assertFalse(result['example_catalog'])
        self.assertEqual(result['pipeline'], 'single')
        self.assertEqual(result['matches'][0]['company'], 'My actual company')

    def test_invalid_uploads_and_unsafe_posting(self):
        self.assertEqual(self.upload(files={'resume': ('resume.exe', RESUME)}).status_code, 422)
        self.assertEqual(self.upload(files={'resume': ('resume.txt', b'x' * (MAX_UPLOAD + 1))}).status_code, 422)
        self.assertEqual(self.upload(files={'resume': ('resume.txt', b'empty')}).status_code, 422)
        self.assertEqual(self.upload(data={'preferences': '{not json'}).status_code, 422)
        jobs, _ = catalog()
        jobs[0]['url'] = 'javascript:alert(1)'
        bad = self.upload(files={'resume': ('resume.txt', RESUME), 'jobs_file': ('jobs.json', json.dumps(jobs))})
        self.assertEqual(bad.status_code, 422)
        self.assertNotIn('javascript', bad.text)
        jobs[0]['url'] = None
        jobs[1]['job_id'] = jobs[0]['job_id']
        with self.assertRaises(ValueError):
            validate_catalog(jobs)

    def test_upload_rate_limit(self):
        self.assertEqual(self.upload().status_code, 202)
        self.assertEqual(self.upload().status_code, 429)

    def test_queued_data_has_ttl_and_is_deletable(self):
        waiting = Queue('matches', connection=self.redis, serializer=JSONSerializer)
        with patch('api.settings.queue', return_value=waiting):
            response = self.upload()
        scan_id = response.json()['id']
        self.assertGreater(self.redis.ttl('payload:' + scan_id), 0)
        self.assertLessEqual(self.redis.ttl('payload:' + scan_id), 3600)
        job = waiting.fetch_job(scan_id)
        self.assertEqual(job.args, [scan_id])
        self.assertEqual(job.description, 'Private resume comparison')
        self.assertEqual(self.client.get('/matches/' + scan_id, headers=AUTH).json()['status'], 'queued')
        self.assertEqual(self.client.delete('/matches/' + scan_id, headers=AUTH).status_code, 204)
        self.assertIsNone(self.redis.get('payload:' + scan_id))

    def test_entire_request_limit(self):
        response = self.upload(files={'resume': ('resume.txt', b'x' * (MAX_BODY + 1))})
        self.assertEqual(response.status_code, 413, response.text)

    def test_model_failure_is_sanitized_and_payload_removed(self):
        with patch('api.tasks.demo_match', side_effect=RuntimeError('private resume secret')):
            created = self.upload().json()
        result = self.client.get('/matches/' + created['id'], headers=AUTH)
        self.assertEqual(result.json()['status'], 'failed')
        self.assertNotIn('private resume secret', result.text)
        self.assertIsNone(self.redis.get('payload:' + created['id']))

    def test_document_parsers(self):
        doc = Document()
        doc.add_paragraph(RESUME.decode())
        buffer = io.BytesIO()
        doc.save(buffer)
        self.assertIn('FastAPI', extract_resume('resume.docx', buffer.getvalue()))
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buffer = io.BytesIO()
        writer.write(buffer)
        with self.assertRaisesRegex(ValueError, 'OCR'):
            extract_resume('resume.pdf', buffer.getvalue())
        page = writer.pages[0]
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({
            NameObject('/F1'): DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})})})
        stream = DecodedStreamObject()
        stream.set_data(b'BT /F1 11 Tf 72 720 Td (Alex Morgan: Python FastAPI engineer with three years building production APIs, PostgreSQL databases and reliable Docker services.) Tj ET')
        page.replace_contents(stream)
        readable_pdf = io.BytesIO()
        writer.write(readable_pdf)
        self.assertIn('FastAPI', extract_resume('resume.pdf', readable_pdf.getvalue()))
        self.assertIn('FastAPI', extract_resume('resume.txt', RESUME))

    def test_live_adapter_calls_selected_existing_pipeline(self):
        class FakeClient:
            diagnostics = {'pair_reviews': {}}
            def __init__(self, config):
                self.config = config
        jobs, _ = catalog()
        output = {'matches': [{'job_id': j['job_id'], 'explanation': 'Grounded explanation.'} for j in jobs[:5]]}
        prefs = Preferences().model_dump()
        with patch('orchestrator.match', return_value=output) as multi, patch('single_agent.match', return_value=output) as single:
            results = live_match(RESUME.decode(), prefs, jobs, client_factory=FakeClient)
            multi.assert_called_once()
            self.assertIn('Location: Remote, US', multi.call_args.args[3][0]['description'])
            self.assertEqual(results[0]['rank'], 1)
            prefs['pipeline'] = 'single'
            live_match(RESUME.decode(), prefs, jobs, client_factory=FakeClient)
            single.assert_called_once()


if __name__ == '__main__':
    unittest.main()
