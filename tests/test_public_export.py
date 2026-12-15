"""Tests for SkillFlux candidate public package export and prepare script."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rolo import MODELS
from rolo.audit import audit
from rolo.collect import attempt, freeze, gate, image_id
from rolo.export_public import export_public
from rolo.fetch import sha
from rolo.storage import Evidence, append, read, write
from test_delivery import Fixture


class PublicExportTests(unittest.TestCase):
    def _build_audited_batch(self, root, *, authorize=True):
        e = Evidence(root)
        image = image_id()
        with patch('rolo.collect.CASES', [None]):
            tasks, jobs, skill, _ = freeze(e, image, fixture=True)
        if authorize:
            sources = read(root / 'sources.json')
            for role in ('skill', 'task', 'artifacts'):
                sources[role]['allowed_uses'] = dict(
                    training=True, redistribution=True, commercial=False, evaluation=True
                )
            (root / 'sources.json').write_text(json.dumps(sources))
        task = next(iter(tasks.values()))
        append(root / 'gates.jsonl', gate(image, task, e.get(task['input_ref'])))
        for job in jobs:
            attempt(e, image, task, job, Fixture(), skill)
        write(root / 'collected.json', {'attempts': 2})
        audit(root)

    def test_unauthorized_batch_blocked(self):
        with TemporaryDirectory() as temp:
            batch = Path(temp) / 'batch'
            self._build_audited_batch(batch, authorize=False)
            with self.assertRaisesRegex(ValueError, 'unauthorized'):
                export_public(batch, Path(temp) / 'pub', allow_fixture=True)

    def test_export_and_prepare_roundtrip(self):
        with TemporaryDirectory() as temp:
            batch = Path(temp) / 'batch'
            pub = Path(temp) / 'public'
            prepared = Path(temp) / 'prepared'
            self._build_audited_batch(batch, authorize=True)
            manifest = export_public(batch, pub, allow_fixture=True)

            self.assertEqual(manifest['schema_version'], 2)
            self.assertEqual(manifest['data_mode'], 'candidate')
            self.assertFalse(manifest['requires_original_skill'])
            self.assertEqual(manifest['splits']['train']['unique_samples'], 1)
            self.assertEqual(manifest['splits']['preview']['unique_samples'], 1)
            for item in manifest['files']:
                target = pub / item['path']
                self.assertTrue(target.is_file(), item['path'])
                self.assertEqual(target.stat().st_size, item['bytes'])
                self.assertEqual(sha(target), item['sha256'])

            proc = subprocess.run(
                [
                    sys.executable,
                    str(pub / 'scripts/prepare.py'),
                    '--package-dir',
                    str(pub),
                    '--out-dir',
                    str(prepared),
                    '--tokenizer-dir',
                    str(MODELS / 'student'),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            report = json.loads((prepared / 'prepare_report.json').read_text())
            self.assertEqual(report['splits']['train'], 1)
            self.assertGreater(report['supervised_tokens'], 0)
            self.assertEqual(report['rejected'], [])
            self.assertIn('"supervised_tokens"', proc.stdout)
