"""Demo runs fully offline: scripted model, embedded documents, real retention grading."""

import io
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rolo import demo
from rolo.storage import lines, read


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / 'demo'

    def test_full_pipeline_offline(self):
        # Any subprocess (Node, Docker) or outbound socket connection fails the test.
        def forbidden(*args, **kwargs):
            raise AssertionError('demo must not spawn processes or open sockets')

        with patch('subprocess.Popen', side_effect=forbidden), patch(
            'subprocess.run', side_effect=forbidden
        ), patch('socket.socket.connect', side_effect=forbidden), patch(
            'socket.create_connection', side_effect=forbidden
        ):
            buffer = io.StringIO()
            with patch('sys.stdout', buffer):
                report = demo.main(['--out', str(self.out)])
        text = buffer.getvalue()
        for section in ['① 任务与轨迹摘要', '② 硬判分', '③ 回执屏蔽对照', '产物路径']:
            self.assertIn(section, text)
        self.assertEqual(
            [(t['task_id'], t['outcome']) for t in report['tasks']],
            [('config-version', 'only_target_drop_failed'), ('license-check', 'passed_after_drop')],
        )
        version, license_case = report['tasks']
        self.assertEqual(
            {arm: row['passed'] for arm, row in version['arms'].items()},
            {'full': True, 'drop': False, 'control': True},
        )
        self.assertEqual(version['arms']['drop']['reply'], 'unknown')
        self.assertEqual(version['fork']['control_token_diff'], 0)
        self.assertEqual(
            {arm: row['passed'] for arm, row in license_case['arms'].items()},
            {'full': True, 'drop': True, 'control': True},
        )
        self.assertEqual(license_case['arms']['drop']['reply'], 'MIT')
        self.assertTrue(all(row['checks'] == {'exact_answer': row['passed']} for t in report['tasks']
                            for row in [t['source'], *t['arms'].values()]))
        summary = read(self.out / 'summary.json')
        self.assertEqual(summary, report['summary'])
        self.assertEqual(summary['outcomes'], {'only_target_drop_failed': 1, 'passed_after_drop': 1})
        self.assertEqual(summary['truncated_requests'], 0)
        self.assertEqual(read(self.out / 'demo_report.json'), report)
        rows = lines(self.out / 'comparisons.jsonl')
        self.assertEqual([r['outcome'] for r in rows], [t['outcome'] for t in report['tasks']])
        self.assertEqual([r['fork']['control'] for r in rows], ['call_2_0', 'call_2_0'])
        turns = lines(self.out / 'turns.jsonl')
        self.assertEqual(len(turns), summary['live_requests'] + summary['replayed_requests'])
        masked = [o for t in turns if t['arm'] == 'drop' for o in t['observations'] if o['masked']]
        self.assertTrue(masked)

    def test_masked_branch_only_blanks_the_target_receipt(self):
        report = demo.execute(self.out)
        entry = report['tasks'][0]
        drop_dir = self.out / 'evidence' / 'runs' / (entry['task_id'] + '.drop')
        requests = lines(drop_dir / 'requests.jsonl')
        final = json.loads((drop_dir / 'evidence' / 'blobs' / 'sha256' / requests[-1]['request_ref']['sha256']).read_bytes())
        tool_messages = [m for m in final['messages'] if m['role'] == 'tool']
        self.assertEqual([m['content'] == '' for m in tool_messages], [True, False])
        source_dir = self.out / 'evidence' / 'runs' / (entry['task_id'] + '.source')
        source_requests = lines(source_dir / 'requests.jsonl')
        source_final = json.loads((source_dir / 'evidence' / 'blobs' / 'sha256' / source_requests[-1]['request_ref']['sha256']).read_bytes())
        source_tools = [m for m in source_final['messages'] if m['role'] == 'tool']
        self.assertTrue(all(m['content'] for m in source_tools))
        self.assertEqual(tool_messages[1], source_tools[1])

    def test_json_flag_prints_machine_readable_report(self):
        buffer = io.StringIO()
        with patch('sys.stdout', buffer):
            demo.main(['--out', str(self.out), '--json'])
        report = json.loads(buffer.getvalue())
        self.assertEqual(report['summary']['tasks'], 2)
        self.assertEqual(read(self.out / 'demo_report.json'), report)

    def test_refuses_to_overwrite_and_reruns_are_deterministic(self):
        first = demo.execute(self.out)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            demo.execute(self.out)
        second = demo.execute(Path(self.temp.name) / 'again')
        for a, b in zip(first['tasks'], second['tasks']):
            self.assertEqual(
                {k: a[k] for k in ('trace', 'fork', 'source', 'arms', 'outcome')},
                {k: b[k] for k in ('trace', 'fork', 'source', 'arms', 'outcome')},
            )
        self.assertEqual(first['summary'], second['summary'])

    def test_module_entry_point(self):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'rolo.demo', '--out', str(self.out)],
            capture_output=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        self.assertIn('only_target_drop_failed', proc.stdout.decode())
        self.assertTrue((self.out / 'demo_report.json').exists())