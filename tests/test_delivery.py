"""End-to-end offline checks using only temporary synthetic fixture data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rolo.audit import audit
from rolo.collect import attempt, freeze, gate, image_id
from rolo.inference import RemoteModel, endpoint, sse
from rolo.inspect import restore, show
from rolo.replay import replay
from rolo.storage import Evidence, append, canonical, lines, read, write
from rolo.verify import seal, validate, verify_signature


class Fixture:
    name = 'fixture'

    def __call__(self, body, turn):
        if turn == 1:
            command = """python3 - <<'PY'
import openpyxl
book=openpyxl.load_workbook('input.xlsx')
ws=book.active
ws['C4']='=C2+C3'
ws['C8']='=SUM(C5:C7)'
ws['C9']='=C4+C8'
book.save('fixed.xlsx')
print('created')
PY"""
            raw = canonical(dict(name='bash', arguments={'command': command})).decode()
            text = '<tool_call>' + raw + '</tool_call>'
        else:
            text = 'fixed.xlsx'
        usage = dict(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        self.generation = dict(usage=usage, token_ids=[1], logprobs=[0], input_ids=[2])
        return sse(self.name, turn, text, usage, 'stop')


class DeliveryTests(unittest.TestCase):
    def test_escape_blocked(self):
        with TemporaryDirectory() as temp:
            e = Evidence(Path(temp) / 'batch')
            with self.assertRaisesRegex(ValueError, 'unsafe state path'):
                restore(e, e.put({'work/../../host': {'mode': 420, 'ref': e.put(b'bad')}}), Path(temp) / 'view')
            self.assertFalse((Path(temp) / 'host').exists())

    def test_changed_feedback_stops_replay(self):
        with TemporaryDirectory() as temp:
            e = Evidence(Path(temp) / 'batch')
            task = dict(input_ref=e.put(b'fixture'))
            with patch('rolo.replay.Box') as mock:
                box = mock.return_value.__enter__.return_value
                box.initial = e.put({})
                write(e.root / 'evidence/runs/fixture/initial.json', box.initial)
                box.call.return_value = (dict(exit_code=0), 'unexpected')
                calls = [dict(call_id=k, name='ls', args={'path': '.'}, exit_code=0) for k in ('a', 'b')]
                msgs = [dict(role='tool', tool_call_id=k, content='expected') for k in ('a', 'b')]
                result = replay(e, 'image', task, {'trace_id': 'fixture'}, calls, msgs)
                self.assertEqual(result['replay_status'], 'rejected')
                self.assertEqual(box.call.call_count, 1)

    def test_private_bundle(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / 'fixture'
            e = Evidence(root)
            image = image_id()
            with patch('rolo.collect.CASES', [None]):
                tasks, jobs, skill, _ = freeze(e, image, fixture=True)
            task = next(iter(tasks.values()))
            append(root / 'gates.jsonl', gate(image, task, e.get(task['input_ref'])))
            for job in jobs:
                attempt(e, image, task, job, Fixture(), skill)
            write(root / 'collected.json', {'attempts': 2})
            audit(root)
            self.assertEqual(read(root / 'quality/metrics.json')['review_samples'], 1)
            self.assertFalse((root / 'training').exists())
            key = Path(temp) / 'key.pub'
            seal(root, key)
            verify_signature(root, key)
            self.assertTrue((root / 'REPRODUCE.md').exists())
            self.assertFalse(list(root.rglob('*.safetensors')))
            self.assertNotIn('mlx==', (root / 'reader/requirements.lock').read_text())
            self.assertEqual(validate(root, regrade=True)['regraded'], 3)
            display = show(root, jobs[0]['job_id'], 1, Path(temp) / 'step1', 1)
            self.assertIn('created', display['results'][0]['stdout'])
            self.assertTrue((Path(temp) / 'step1/work/fixed.xlsx').is_file())
            self.assertNotIn('ledger-audit', str(lines(root / 'review/samples.jsonl')))
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                seal(root, key)
            extra = root / 'extra.json'
            extra.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'inventory'):
                verify_signature(root, key)
            extra.unlink()
            with (root / 'review/supervision.jsonl').open('ab') as dest:
                dest.write(b' ')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                verify_signature(root, key)

    def test_remote_openai_teacher_roundtrip(self):
        usage = dict(prompt_tokens=2, completion_tokens=2, total_tokens=4)

        def remote_handler(path, body):
            req = json.loads(body)
            turn = sum(m['role'] == 'assistant' for m in req['messages']) + 1
            if turn == 1:
                text = (
                    '<tool_call>{"name":"bash","arguments":{"command":"python3 - <<\'PY\'\\n'
                    'from openpyxl import load_workbook\\nwb = load_workbook(\'input.xlsx\')\\nws = wb.active\\n'
                    'ws[\'C4\'] = \'=C2+C3\'\\nws[\'C8\'] = \'=C5+C6+C7\'\\nws[\'C9\'] = \'=C4+C8\'\\n'
                    'wb.save(\'fixed.xlsx\')\\nPY"}}</tool_call>'
                )
            else:
                text = 'fixed.xlsx'
            return sse('Qwen/Qwen3-32B-AWQ', turn, text, usage, 'stop')

        with endpoint(remote_handler, 'colab-secret') as port, TemporaryDirectory() as temp:
            root = Path(temp) / 'remote'
            e = Evidence(root)
            image = image_id()
            url = f'http://127.0.0.1:{port}'
            with patch('rolo.collect.CASES', [None]):
                tasks, jobs, skill, _ = freeze(
                    e, image, remote_url=url, remote_model='Qwen/Qwen3-32B-AWQ', repetitions=1
                )
            task = next(iter(tasks.values()))
            append(root / 'gates.jsonl', gate(image, task, e.get(task['input_ref'])))
            model = RemoteModel('Qwen/Qwen3-32B-AWQ', url, api_key='colab-secret')
            for job in jobs:
                attempt(e, image, task, job, model, skill)
            write(root / 'collected.json', {'attempts': 2})
            audit(root)
            key = Path(temp) / 'remote.pub'
            seal(root, key)
            verify_signature(root, key)
            self.assertEqual(validate(root)['sample_count'], 1)
            self.assertFalse((root / 'teacher-tokenizer').exists())
