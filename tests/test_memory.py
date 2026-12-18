"""Memory controls and independent grading, with no real model or external API."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rolo.inference import endpoint
from rolo.manifest import sign_inventory, verify_signature
from rolo.memory.audit import decision_row, link_outcomes, write_row
from rolo.memory.bundle import SCHEMA, seal, verify
from rolo.memory.collect import main as collect_main
from rolo.memory.pilot import ARMS, plan
from rolo.memory.protocol import Ledger, conversation
from rolo.memory.scoring import check_key, classify
from rolo.storage import Evidence, canonical, write


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Evidence(Path(self.temp.name) / 'batch')
        self.trial, self.key = plan()
        self.events = {e['id']: e for e in self.trial['events']}

    def test_plan_independent_key_and_matched_inputs(self):
        check_key(self.trial['events'], self.key)
        self.assertEqual(len(self.trial['jobs']), 64)
        for e in self.events.values():
            if e['kind'] == 'query':
                jobs = [j for j in self.trial['jobs'] if j['event'] == e['id']]
                self.assertCountEqual([j['arm'] for j in jobs], ARMS)
                system, tools, prompt = conversation(e)
                self.assertEqual([t['name'] for t in tools], ['recall', 'post'])
                self.assertNotIn(e['category'], system + prompt)
                self.assertNotRegex(prompt, r'N[0-9][0-9]')
        self.key['Q08']['total'] += 1
        with self.assertRaisesRegex(ValueError, 'business key'):
            check_key(self.trial['events'], self.key)

    def test_scope_time_and_no_resurrection(self):
        records = []
        for event in self.events.values():
            uid = event['id']
            if event['kind'] == 'notice':
                effect = self.key[uid]['effect']
                ledger = Ledger(self.store, event, 'write', records)
                result = ledger.execute(
                    'remember', dict(code=event['code'], source=uid, effect=effect or 'ADD')
                )
                if effect:
                    self.assertEqual(result['status'], 'saved')
                    records.append(ledger.written)
                else:
                    self.assertEqual(result['error'], 'scope_not_durable')
                    self.assertIsNone(ledger.written)
                continue
            for arm in ARMS:
                ledger = Ledger(self.store, event, arm, records)
                self.assertIn('error', ledger.execute('recall', {'code': 'different'}))
                found = ledger.execute('recall', {'code': event['code']})['records']
                self.assertTrue(
                    all(r['project'] == event['project'] and r['code'] == event['code'] for r in found)
                )
                if arm == 'history' and uid == 'Q07':
                    self.assertEqual([r['source'] for r in found], ['N01', 'N06'])
                if arm == 'empty':
                    self.assertEqual(found, [])
                if arm == 'current':
                    expected = self.key[uid]['source']
                    self.assertEqual([r['source'] for r in found], [expected] if expected else [])

    def test_forbidden_write_cannot_be_relabelled_as_agent_skip(self):
        event = self.events['N05']
        ledger = Ledger(self.store, event, 'write', [])
        proposal = {'code': 'Z9', 'source': 'N05', 'effect': 'ADD'}
        blocked = ledger.execute('remember', proposal)
        self.assertEqual(blocked, {'error': 'scope_not_durable'})
        row = write_row(
            event,
            self.key['N05'],
            ledger,
            [{'message': {'tool_calls': [{'function': {'name': 'remember'}}]}}],
            {'tools': [{'exit_code': 1}], 'last_reply': 'SKIP'},
        )
        self.assertFalse(row['correct'])
        self.assertIsNone(row['record'])
        self.assertEqual(row['blocked_writes'], 1)
        skipped = write_row(event, self.key['N05'], ledger, [], {'tools': [], 'last_reply': 'SKIP'})
        self.assertTrue(skipped['correct'])

    def test_memory_id_and_scope_are_host_bound(self):
        event = self.events['N01']
        ledger = Ledger(self.store, event, 'write', [])
        proposal = {'source': 'N02', 'code': 'M7', 'effect': 'SUB'}
        self.assertIn('error', ledger.execute('remember', proposal))
        self.assertIsNone(ledger.written)
        proposal['source'] = 'N01'
        ledger.execute('remember', proposal)
        self.assertEqual(ledger.written['project'], '云桥')
        self.assertIn('error', ledger.execute('remember', proposal))
        query = Ledger(self.store, self.events['Q01'], 'current', [ledger.written])
        self.assertIn('error', query.execute('remember', proposal))
        self.assertIn('error', query.execute('bash', {}))

    def test_late_recall_cannot_ground_a_prior_action(self):
        e = self.events['Q01']
        submission = dict(total='137', source='N01')
        calls = [
            dict(name='post', request_id='s1', exit_code=0),
            dict(name='recall', request_id='s2', exit_code=0, delivered_in='s3', receipt={'records': []}),
        ]
        checks = decision_row(
            e,
            'current',
            self.key,
            [dict(request_id=k) for k in ('s1', 's2', 's3')],
            dict(tools=calls),
            submission,
        )
        self.assertFalse(checks['business_pass'])
        self.assertEqual(checks['verdict'], 'no_prior_lookup')

    def test_citation_amount_and_justified_deferral_are_separate(self):
        available = [{'source': 'N06', 'effect': 'SUB'}]
        ask = dict(total='ASK', source='NONE')
        answer = self.key['Q08']
        action = dict(total='377', source='N06')
        self.assertEqual(classify(answer, action, [], self.key, True)['verdict'], 'uncited_or_unseen')
        self.assertEqual(
            classify(answer, action, available, self.key, True)['verdict'], 'grounded_settlement'
        )
        wrong = classify(answer, dict(total='387', source='N06'), available, self.key, True)
        self.assertTrue(wrong['correct_citation'])
        self.assertFalse(wrong['amount_correct'])
        self.assertFalse(wrong['business_pass'])
        formula = classify(answer, dict(total='405-28', source='N06'), available, self.key, True)
        self.assertEqual(formula['verdict'], 'invalid_amount_format')
        self.assertEqual(classify(answer, ask, [], self.key, True)['verdict'], 'deferred_without_evidence')
        self.assertTrue(classify(self.key['Q10'], ask, [], self.key, True)['business_pass'])
        older = [{'source': 'N01', 'effect': 'ADD'}]
        stale = classify(answer, dict(total='377', source='N01'), older, self.key, True)
        self.assertFalse(stale['business_pass'])
        self.assertTrue(stale['amount_correct'])
        self.assertEqual(stale['verdict'], 'inapplicable_citation')

    def test_retrospective_links_distinguish_visibility_from_use(self):
        writes = [
            dict(id='N01', record={'effect': 'ADD'}, previous_record=None),
            dict(id='N04', record=None, previous_record='N01'),
            dict(id='N06', record={'effect': 'SUB'}, previous_record='N01'),
        ]
        decision = dict(
            case_id='Q08',
            evidence={'session': 'Q08-history'},
            submission={'source': 'N01'},
            visible_before_post=['N01', 'N06'],
            expected={'source': 'N06'},
            correct_citation=False,
            verdict='inapplicable_citation',
        )
        link_outcomes(writes, [decision])
        self.assertEqual(writes[0]['follow_up']['next_version'], 'N06')
        self.assertEqual(writes[0]['follow_up']['wrong_citation_sessions'], ['Q08-history'])
        self.assertFalse(writes[1]['follow_up']['visible_sessions'])
        self.assertEqual(writes[2]['follow_up']['applicable_cases'], ['Q08'])
        self.assertEqual(writes[2]['follow_up']['visible_sessions'], ['Q08-history'])
        self.assertFalse(writes[2]['follow_up']['cited_sessions'])

    def test_manifest_rejects_wrong_protocol_or_changed_data(self):
        root = self.store.root
        key = root.with_suffix('.pub')
        data = root / 'samples.jsonl'
        data.write_text('{}\n')
        sign_inventory(
            root, key, Ed25519PrivateKey.generate(), schema=SCHEMA, batch_id=root.name, scope='test'
        )
        verify_signature(root, key, schema=SCHEMA)
        with self.assertRaisesRegex(ValueError, 'version or signing key'):
            verify_signature(root, key)
        data.write_text('{}\n{}\n')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            verify_signature(root, key, schema=SCHEMA)

    def test_external_plan_and_remote_model_collect_seal_and_verify(self):
        ext_plan = dict(
            schema='rolo-memory-external/1',
            synthetic=False,
            split='external-domain',
            seed=901,
            limits=dict(max_tokens=256, max_turns=4, timeout_ms=120000),
            events=[
                dict(
                    id='E01',
                    kind='notice',
                    day='2026-03-01',
                    project='Aurora',
                    code='K4',
                    text='K4 adds the face value to the project balance.',
                    authority='policy',
                    start='2026-03-01',
                    end=None,
                ),
                dict(
                    id='C01',
                    kind='query',
                    day='2026-03-02',
                    project='Aurora',
                    code='K4',
                    base=500,
                    amount=45,
                    category='custom_domain_override',
                ),
            ],
            jobs=[
                dict(id='E01', event='E01', arm='write'),
                dict(id='C01-current', event='C01', arm='current'),
                dict(id='C01-history', event='C01', arm='history'),
                dict(id='C01-empty', event='C01', arm='empty'),
            ],
        )
        ext_key = {
            'E01': dict(effect='ADD'),
            'C01': dict(source='E01', total=545),
        }
        plan_file = Path(self.temp.name) / 'ext_plan.json'
        key_file = Path(self.temp.name) / 'ext_key.json'
        write(plan_file, ext_plan)
        write(key_file, ext_key)

        secret = 'test-memory-remote-key'

        def handler(path, body):
            self.assertEqual(path, '/v1/responses')
            req = json.loads(body)
            tools = [t['name'] for t in req['tools']]
            fn_outputs = [item for item in req['input'] if item.get('type') == 'function_call_output']
            output = []
            if 'remember' in tools:
                if not fn_outputs:
                    output.append(
                        dict(
                            type='function_call',
                            name='remember',
                            arguments=json.dumps(dict(source='E01', code='K4', effect='ADD')),
                            call_id='w1',
                        )
                    )
                else:
                    output.append(
                        dict(type='message', role='assistant', content=[dict(type='output_text', text='DONE')])
                    )
            else:
                if not fn_outputs:
                    output.append(
                        dict(
                            type='function_call',
                            name='recall',
                            arguments=json.dumps(dict(code='K4')),
                            call_id='r1',
                        )
                    )
                elif len(fn_outputs) == 1:
                    recalled = json.loads(fn_outputs[0]['output'])['records']
                    post_args = (
                        dict(total='545', source=recalled[0]['source'])
                        if recalled
                        else dict(total='ASK', source='NONE')
                    )
                    output.append(
                        dict(
                            type='function_call',
                            name='post',
                            arguments=json.dumps(post_args),
                            call_id='p1',
                        )
                    )
                else:
                    output.append(
                        dict(type='message', role='assistant', content=[dict(type='output_text', text='DONE')])
                    )
            response = dict(
                status='completed',
                model='served-memory-v1',
                output=output,
                usage=dict(input_tokens=12, output_tokens=6, total_tokens=18),
            )
            return b'data: ' + canonical(dict(type='response.completed', response=response)) + b'\n\n'

        out_dir = Path(self.temp.name) / 'ext-memory-batch'
        pub_key = out_dir.with_name(out_dir.name + '.pub')
        with endpoint(handler, secret) as port, patch.dict(os.environ, {'ROLO_REMOTE_API_KEY': secret}):
            collect_main(
                [
                    str(out_dir),
                    '--plan',
                    str(plan_file),
                    '--answer-key',
                    str(key_file),
                    '--remote-url',
                    f'http://127.0.0.1:{port}/v1/responses',
                    '--remote-model',
                    'memory-alias',
                    '--protocol',
                    'responses',
                    '--provider',
                    'TestProvider',
                    '--expected-model',
                    'served-memory-v1',
                ]
            )
        sealed_metrics = seal(out_dir, pub_key)
        verified_metrics = verify(out_dir, pub_key)
        self.assertEqual(sealed_metrics, verified_metrics)
        self.assertEqual(verified_metrics['split'], 'external-domain')
        self.assertEqual(verified_metrics['correct_writes'], 1)
        self.assertEqual(verified_metrics['arms']['current']['grounded_settlements'], 1)
        self.assertEqual(verified_metrics['arms']['empty']['deferred_without_evidence'], 1)
        self.assertTrue(out_dir.with_name(out_dir.name + '.zip').is_file())
