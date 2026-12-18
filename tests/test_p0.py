import json
from io import BytesIO
import os
import secrets
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from openpyxl import load_workbook
from rolo import MODELS
from rolo.audit import metrics
from rolo.capture import decode_response, SYSTEM
from rolo.checks import check_generation, detached, skill_prompt, reconcile
from rolo.collect import attempt, freeze, image_id, SKILL
from rolo.grade import grade
from rolo.inference import (
    JSONToolAdapter,
    LocalModel,
    OpenAICompatibleLocalModel,
    decode_calls,
    render_request,
    sse,
)
from rolo.labels import method_issue, render, superseded_outputs, targets
from rolo.sandbox import TOOLS, Box, format_tool_output, grade_many
from rolo.storage import Evidence, lines
from rolo.tasks import ledger, references, CASES


class ProtocolTests(unittest.TestCase):
    def test_method_is_separate_from_workbook_grade(self):
        task, _ = ledger(0)

        def command(body):
            return [dict(name='bash', args=dict(command="python3 - <<'PY'\n" + body + '\nPY'))]

        direct = command("ws['C4'] = '=C2+C3'  # for this subtotal")
        self.assertIsNone(method_issue(task, direct))
        self.assertIn('loop', method_issue(task, command("for key in cells: ws[key] = '=C2+C3'")))
        self.assertIn('one bash', method_issue(task, direct + direct))
        self.assertIsNone(method_issue({'prompt': 'repair'}, direct + direct))

    def test_preview_only_contains_observed_cells(self):
        for i in range(len(CASES)):
            task, original = ledger(i)
            preview = task['prompt'].split('\n\n')[1]
            sheet = load_workbook(BytesIO(original)).active
            cells = {
                key: val
                for row in preview.splitlines()
                for key, val in (field.split(': ', 1) for field in row.split(' | '))
            }
            self.assertEqual({k for k, v in cells.items() if v == '?'}, set(task['targets']))
            for row in sheet:
                for cell in row:
                    self.assertEqual(cells[cell.coordinate], '?' if cell.data_type == 'f' else str(cell.value))

    def test_ambiguous_grades_block_comparison(self):
        rows = [
            dict(arm=arm, verdict=verdict, usage=usage)
            for arm, verdict, usage in [
                ('with', 'pass', 'injected'),
                ('with', 'fail', 'none'),
                ('without', 'pass', 'none'),
                ('without', 'ungraded', 'none'),
            ]
        ]
        result = metrics(rows)
        self.assertIsNone(result['lift_pp'])
        self.assertEqual(result['by_arm']['with']['started'], 2)
        self.assertEqual(result['by_arm']['with']['injected'], 1)
        self.assertEqual(result['by_arm']['without']['rate_graded'], 1)

    def test_overwritten_workbook_not_selected(self):
        with TemporaryDirectory() as tmp:
            e = Evidence(tmp)
            old = e.put({'work/fixed.xlsx': {'ref': e.put(b'bad')}})
            final = e.put({'work/fixed.xlsx': {'ref': e.put(b'good')}})
            calls = []
            msgs = []
            for cid, before, after in [('a', e.put({}), old), ('b', old, final), ('c', final, final)]:
                calls.append(
                    dict(
                        call_id=cid,
                        name='bash',
                        args=dict(command=cid),
                        before=before,
                        after=after,
                        exit_code=0,
                        tool_result_ref=e.put('ok'),
                        truncated=False,
                        delivered_in='next',
                    )
                )
                msgs.append(dict(role='assistant', tool_calls=[dict(id=cid)]))
            label, _ = targets(msgs, calls, 'review', superseded=superseded_outputs(e, calls))
            self.assertEqual(label['target_call_ids'], ['b', 'c'])
            self.assertEqual(label['excluded_calls'], [dict(call_id='a', reason='superseded_output')])

    def test_qwen_tool_request_preserves_wire_payload(self):
        from transformers import AutoTokenizer

        renderer = AutoTokenizer.from_pretrained(MODELS / 'teacher', local_files_only=True)
        msg = dict(
            role='assistant',
            content=None,
            tool_calls=[
                dict(id='a', type='function', function=dict(name='bash', arguments='{"command":"ls"}'))
            ],
        )
        req = dict(
            messages=[
                dict(role='user', content='list'),
                msg,
                dict(role='tool', tool_call_id='a', content='file.xlsx'),
            ],
            tools=[dict(type='function', function=x) for x in TOOLS],
        )
        original = json.dumps(req)
        rendered = render_request(renderer, req)
        self.assertIn('"command": "ls"', rendered)
        self.assertIn('file.xlsx', rendered)
        self.assertEqual(original, json.dumps(req))

    def test_invalid_tool_json(self):
        for text in (
            '<tool_call>{"name":"bash"',
            '<tool_call>not json</tool_call>',
            '<tool_call>{"name":"bash","arguments":[]}</tool_call>',
        ):
            with self.assertRaises(ValueError):
                decode_calls(text, 1)
            out = sse('fixture', 1, text, {}, 'stop')
            msg, reason, _ = decode_response(out)
            self.assertNotIn('tool_calls', msg)
            gen = dict(output=text, finish_reason='stop')
            row = dict(message=msg, source_seq=1, finish_reason=reason)
            self.assertIn('invalid_tool_call', check_generation(gen, row))
            with self.assertRaisesRegex(ValueError, 'generation and response'):
                check_generation(dict(gen, output='fixed.xlsx'), row)
        with self.assertRaises(ValueError):
            decode_response(b'data: {}\n\n')

    def test_truncation_modes_tail_and_head_tail(self):
        long_text = 'H' * 2000 + 'M' * 3500 + 'T' * 4000
        tail_out, tail_clipped = format_tool_output(long_text, 0, 'tail')
        self.assertTrue(tail_clipped)
        self.assertEqual(tail_out, '[truncated to last 6000 chars]\n' + long_text[-6000:] + '\n[exit 0]')

        ht_out, ht_clipped = format_tool_output(long_text, 2, 'head_tail')
        self.assertTrue(ht_clipped)
        self.assertEqual(
            ht_out,
            'H' * 2000 + '\n[... truncated 3500 chars ...]\n' + 'T' * 4000 + '\n[exit 2]',
        )
        short_out, short_clipped = format_tool_output('ok', 0, 'head_tail')
        self.assertFalse(short_clipped)
        self.assertEqual(short_out, 'ok\n[exit 0]')

    def test_model_adapters_gc_policy_and_vllm_local_model(self):
        from io import BytesIO
        from types import SimpleNamespace

        adapter = JSONToolAdapter()
        content, calls = adapter.decode_calls('```json\n{"name":"bash","arguments":{"command":"ls"}}\n```', 2)
        self.assertEqual(content, '')
        self.assertEqual(calls[0]['id'], 'call_2_0')
        self.assertEqual(calls[0]['function'], {'name': 'bash', 'arguments': '{"command":"ls"}'})
        plain, no_calls = adapter.decode_calls('All done.', 2)
        self.assertEqual((plain, no_calls), ('All done.', []))

        # Verify LocalModel conditional GC trigger without loading MLX weights.
        dummy = LocalModel.__new__(LocalModel)
        dummy.gc_interval = 4
        dummy.gc_memory_gb = 10.0
        dummy._cold_resets = 1
        dummy._oom_failures = 0
        dummy._last_peak_gb = 2.0
        fake_mx = SimpleNamespace(clear_cache=lambda: None, get_active_memory=lambda: int(2e9))
        with patch('rolo.inference.gc.collect') as mock_gc:
            self.assertFalse(dummy._maybe_reclaim_memory(fake_mx))
            self.assertEqual(mock_gc.call_count, 0)
            dummy._cold_resets = 4
            self.assertTrue(dummy._maybe_reclaim_memory(fake_mx))
            self.assertEqual(mock_gc.call_count, 1)
            dummy._cold_resets = 5
            dummy._last_peak_gb = 12.5
            self.assertTrue(dummy._maybe_reclaim_memory(fake_mx))
            self.assertEqual(mock_gc.call_count, 2)

        # Verify OpenAICompatibleLocalModel captures token_ids, logprobs and origin='vllm_local'.
        vllm_payload = dict(
            id='cmpl-1',
            model='local-qwen-vllm',
            prompt_token_ids=[11, 12, 13, 14],
            choices=[
                dict(
                    index=0,
                    finish_reason='tool_calls',
                    token_ids=[21, 22, 23],
                    message=dict(
                        role='assistant',
                        reasoning_content='check dir',
                        content='',
                        tool_calls=[
                            dict(id='tc1', type='function', function=dict(name='ls', arguments='{"path":"."}'))
                        ],
                    ),
                    logprobs=dict(content=[dict(logprob=-0.1), dict(logprob=-0.2), dict(logprob=-0.05)]),
                )
            ],
            usage=dict(prompt_tokens=4, completion_tokens=3, total_tokens=7),
        )

        class FakeResp:
            def __enter__(self):
                return iter([json.dumps(vllm_payload).encode()])

            def __exit__(self, *_):
                pass

        vllm = OpenAICompatibleLocalModel('local-qwen-vllm', 'http://127.0.0.1:8000/v1', thinking=True, session_seed=50)
        vllm.opener.open = lambda req, timeout=None: FakeResp()
        wire = vllm(
            json.dumps(
                dict(
                    model='local-qwen-vllm',
                    stream=True,
                    max_tokens=256,
                    messages=[dict(role='user', content='hi')],
                    tools=[],
                )
            ).encode(),
            1,
        )
        msg, reason, usage = decode_response(wire)
        self.assertEqual(vllm.generation['origin'], 'vllm_local')
        self.assertFalse(vllm.generation['remote'])
        self.assertEqual(vllm.generation['seed'], 50)
        self.assertEqual(reason, 'tool_calls')
        self.assertEqual(usage['prompt_tokens'], 4)
        self.assertEqual(usage['completion_tokens'], 3)
        self.assertIsNone(
            check_generation(
                vllm.generation, dict(message=msg, source_seq=1, finish_reason=reason)
            )
        )

        # Also verify non-default JSON adapter roundtrips through format_generation and check_generation.
        vllm_json = OpenAICompatibleLocalModel(
            'local-qwen-vllm', 'http://127.0.0.1:8000/v1', thinking=True, session_seed=50, adapter='json'
        )
        vllm_json.opener.open = lambda req, timeout=None: FakeResp()
        wire_json = vllm_json(
            json.dumps(
                dict(
                    model='local-qwen-vllm',
                    stream=True,
                    max_tokens=256,
                    messages=[dict(role='user', content='hi')],
                    tools=[],
                )
            ).encode(),
            1,
        )
        msg_json, reason_json, _ = decode_response(wire_json)
        self.assertEqual(vllm_json.generation['adapter'], 'json')
        self.assertIsNone(
            check_generation(
                vllm_json.generation, dict(message=msg_json, source_seq=1, finish_reason=reason_json)
            )
        )

    def test_static_residual(self):
        args = [dict(type='function', function=x) for x in TOOLS]
        skill = SKILL.read_text()
        for text in (
            'as the above guide says',
            'read the Skill',
            '/Users/foo/private',
            '参照上文指南',
            'ledger-audit',
            skill.splitlines()[-1],
        ):
            with self.assertRaises(ValueError):
                detached(
                    [dict(role='system', content=skill_prompt(skill)), dict(role='user', content=text)],
                    args,
                    skill,
                )

    def test_unstable_input_and_engine_failure(self):
        t, b = ledger(1)
        self.assertEqual(ledger(1)[1], b)
        with self.assertRaises(RuntimeError):
            grade(t, b[:-1], b)
        with patch('rolo.sandbox.docker', side_effect=RuntimeError('timeout')):
            self.assertEqual(grade_many('image', t, b, [b])[0]['verdict'], 'ungraded')

    def test_mask_mixed_calls(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODELS / 'student', local_files_only=True)
        tools = [dict(type='function', function=t) for t in TOOLS]
        batch, calls, feedback = [], [], []
        for cid, command, exit_code in (('a', 'ls input.xlsx', 0), ('b', 'ls nonexistent', 2)):
            args = dict(command=command)
            batch.append(dict(id=cid, type='function', function=dict(name='bash', arguments=args)))
            calls.append(
                dict(
                    call_id=cid,
                    name='bash',
                    args=args,
                    before={'sha256': 'x'},
                    after={'sha256': 'x'},
                    tool_result_ref={'sha256': cid},
                    delivered_in='next',
                    exit_code=exit_code,
                    truncated=False,
                )
            )
            feedback.append(dict(role='tool', tool_call_id=cid, content='tool-only feedback'))
        messages = [
            dict(role='user', content='check'),
            dict(role='assistant', tool_calls=batch),
            *feedback,
            dict(role='assistant', content='unverified claims'),
        ]
        labels, _ = targets(messages, calls, 'review')
        view = render(tok, messages, tools, labels)
        (interval,) = view['intervals']
        self.assertEqual(interval['call_id'], 'a')
        target = tok.decode(view['input_ids'][interval['start'] : interval['end']])
        self.assertIn('ls input.xlsx', target)
        for excluded in ('nonexistent', 'tool-only feedback', 'unverified claims'):
            self.assertNotIn(excluded, target)

    def test_mask(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODELS / 'student', local_files_only=True)
        tools = [dict(type='function', function=x) for x in TOOLS]
        msgs = [dict(role='system', content=SYSTEM), dict(role='user', content='inspect')]
        rows = []
        for i, name in enumerate(('missing', 'input', 'input')):
            args = dict(command='ls ' + name)
            msgs.extend(
                [
                    dict(
                        role='assistant',
                        tool_calls=[
                            dict(id=str(i), type='function', function=dict(name='bash', arguments=args))
                        ],
                    ),
                    dict(role='tool', tool_call_id=str(i), content='tool feedback'),
                ]
            )
            rows.append(
                dict(
                    name='bash',
                    args=args,
                    call_id=str(i),
                    before={'sha256': 'a'},
                    after={'sha256': 'a'},
                    tool_result_ref={'sha256': 'b'},
                    exit_code=int(i == 0),
                    truncated=False,
                    delivered_in='next',
                )
            )
        msgs.append(dict(role='assistant', content='fixed.xlsx'))
        label, _ = targets(msgs, rows, 'confirmed')
        self.assertEqual(label['target_call_ids'], ['1'])
        self.assertEqual(label['target_message_indices'], [4, 8])
        rendered = render(tok, msgs, tools, label)
        text = ''.join(tok.decode(rendered['input_ids'][s['start'] : s['end']]) for s in rendered['intervals'])
        self.assertIn('ls input', text)
        self.assertIn('fixed.xlsx<|im_end|>', text)
        for excluded in ('missing', 'feedback', '<think>', 'inspect'):
            self.assertNotIn(excluded, text)


class Scripted:
    name = 'fixture'
    tool = 'bash'

    def __call__(self, raw, turn):
        if turn == 1:
            cmd = 'printf err >&2; python3 -c \'print("x"*185000)\'; echo end'
            text = (
                '<tool_call>' + json.dumps({'name': self.tool, 'arguments': {'command': cmd}}) + '</tool_call>'
            )
        else:
            text = 'fixed.xlsx'
        usage = dict(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        self.generation = dict(usage=usage, token_ids=[1], logprobs=[0], input_ids=[2])
        return sse(self.name, turn, text, usage, 'stop')


class SandboxTests(unittest.TestCase):
    def test_loopback_secrets_never_enter_evidence(self):
        with TemporaryDirectory() as tmp:
            e = Evidence(tmp)
            image = image_id()
            tasks, jobs, skill, _ = freeze(e, image, fixture=True)
            sentinel = secrets.token_hex(32)
            with (
                patch.dict(os.environ, {'ROLO_TEST_SECRET': sentinel}),
                patch('rolo.capture.secrets.token_hex', return_value=sentinel),
            ):
                attempt(e, image, tasks[jobs[0]['task_id']], jobs[0], Scripted(), skill)
            for path in e.root.rglob('*'):
                if path.is_file():
                    self.assertFalse(sentinel.encode() in path.read_bytes(), path.name)

    def test_file_history_and_intra_step_boundary(self):
        with TemporaryDirectory() as tmp:
            e = Evidence(tmp)
            with Box(image_id(), ledger(0)[1], e) as box:
                calls = [
                    ('write', dict(path='a', content='one')),
                    ('edit', dict(path='a', old='one', new='two')),
                    ('edit', dict(path='a', old='two', new='three')),
                    ('bash', dict(command='mv a b')),
                    ('bash', dict(command='rm b; echo temporary > transient; cat transient; rm transient')),
                ]
                after = box.initial
                snapshots = []
                for n, (name, args) in enumerate(calls):
                    row, visible = box.call(str(n), name, args)
                    self.assertEqual(row['exit_code'], 0)
                    self.assertEqual(row['before'], after)
                    after = row['after']
                    snapshots.append(json.loads(e.get(after)))
                self.assertEqual([e.get(s['work/a']['ref']) for s in snapshots[:3]], [b'one', b'two', b'three'])
                self.assertEqual(snapshots[2]['work/a'], snapshots[3]['work/b'])
                self.assertEqual(after, box.initial)
                self.assertIn('temporary', visible)
                self.assertNotIn('work/transient', snapshots[-1])
                raw_tree = box.snapshot_files()
                self.assertEqual(raw_tree['work/input.xlsx']['ref']['sha256'], box._known_blobs[raw_tree['work/input.xlsx']['ref']['sha256']]['sha256'])
                with Box(image_id(), ledger(0)[1], e, strict_snapshots=True) as strict_box:
                    self.assertEqual(strict_box.initial, box.initial)
                    s1, _ = strict_box.call('0', 'write', dict(path='a', content='one'))
                    s2, _ = strict_box.call('1', 'edit', dict(path='a', old='one', new='two'))
                    self.assertEqual(json.loads(e.get(s1['after'])), snapshots[0])
                    self.assertEqual(json.loads(e.get(s2['before'])), snapshots[0])
                    self.assertEqual(json.loads(e.get(s2['after'])), snapshots[1])

    def test_rejected_tool_is_not_a_sandbox_execution(self):
        with TemporaryDirectory() as tmp:
            e = Evidence(tmp)
            image = image_id()
            tasks, jobs, skill, _ = freeze(e, image, fixture=True)
            task = tasks[jobs[0]['task_id']]
            model = Scripted()
            model.tool = 'unknown_tool'
            trace = attempt(e, image, task, jobs[0], model, skill)
            history, _, _, tools = reconcile(e, trace, task, skill)
            self.assertEqual(tools, [])
            self.assertIn('not found', history[-2]['content'])
            labels, _ = targets(history, tools, 'review')
            self.assertEqual(labels['excluded_calls'][0]['reason'], 'rejected_by_pi')
            self.assertEqual(labels['target_call_ids'], [])

    def test_snapshots_and_isolation(self):
        with TemporaryDirectory() as tmp:
            e = Evidence(tmp)
            with Box(image_id(), ledger(0)[1], e) as box:
                step, _ = box.call(
                    'x', 'bash', {'command': 'echo first > "$TMPDIR/mark"; echo ok > "$HOME/mark"'}
                )
                snap = json.loads(e.get(step['after']))
                self.assertEqual(e.get(snap['tmp/mark']['ref']), b'first\n')
                self.assertIn('home/mark', snap)
                self.assertNotEqual(
                    box.call('y', 'bash', {'command': 'echo nope > input.xlsx'})[0]['exit_code'], 0
                )
                with self.assertRaises(RuntimeError):
                    box.call('z', 'bash', {'command': 'ln -s /etc/passwd link'})
            with Box(image_id(), ledger(0)[1], e) as clean:
                self.assertNotIn('tmp/mark', json.loads(e.get(clean.initial)))

    def test_office_user_profile(self):
        with TemporaryDirectory() as tmp, Box(image_id(), ledger(0)[1], Evidence(tmp)) as box:
            step, _ = box.call(
                'check', 'bash', {'command': 'libreoffice --headless --convert-to csv input.xlsx'}
            )
            self.assertEqual(step['exit_code'], 0)
            self.assertIn('work/input.csv', json.loads(box.store.get(step['after'])))

    def test_pi_long_output_and_wrong_answer(self):
        with TemporaryDirectory() as tmp:
            e = Evidence(tmp)
            image = image_id()
            tasks, jobs, skill, _ = freeze(e, image, fixture=True)
            job = jobs[0]
            task = tasks[job['task_id']]
            trace = attempt(e, image, task, job, Scripted(), skill)
            self.assertEqual(trace['verdict'], 'fail')
            history, _, _, tools = reconcile(e, trace, task, skill)
            raw = json.loads(e.get(tools[0]['raw_output_ref']))
            self.assertEqual(raw['stdout']['bytes'], 185005)
            self.assertEqual(e.get(raw['stderr']), b'err')
            self.assertTrue(tools[0]['truncated'])
            self.assertEqual(history[-2]['content'], e.get(tools[0]['model_visible_output_ref']).decode())
            path = e.root / 'evidence/runs' / trace['trace_id']
            events = lines(path / 'events.jsonl')
            with patch(
                'rolo.checks.lines', side_effect=lambda p: events[1:] if p.name == 'events.jsonl' else lines(p)
            ):
                with self.assertRaisesRegex(ValueError, 'pi count'):
                    reconcile(e, trace, task, skill)

    def test_excel_reference_solutions_and_mutants(self):
        for i in range(len(CASES)):
            task, frozen = ledger(i)
            tests = list(references(task, frozen))
            grades = grade_many(image_id(), task, frozen, [b for _, b, _ in tests])
            for (name, _, expected), result in zip(tests, grades):
                self.assertEqual(expected, result['verdict'], (i, name, result.get('reason')))
