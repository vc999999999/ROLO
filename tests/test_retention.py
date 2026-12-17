"""Small Pi continuations. No paid endpoints, model downloads or Docker required."""

from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rolo.checks import model_view
from rolo.inference import render_request, sse
from rolo.manifest import verify_signature
from rolo.retention.__main__ import main
from rolo.retention.fork import delta
from rolo.retention.kv import Snapshots, verify_snapshot
from rolo.retention.trial import SCHEMA, collect, evaluate, settings, validate
from rolo.storage import canonical, lines


class BytesTokenizer:
    all_special_ids = [256]

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, **kwargs):
        return canonical([messages, kwargs['tools']]).decode()

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class Deterministic:
    name = 'test-local'
    thinking = False
    tokenizer = BytesTokenizer()

    def __init__(self, recover=False, no_lookup=False, truncate_drop=False):
        self.recover, self.no_lookup = recover, no_lookup
        self.truncate_drop = truncate_drop
        self.live = []
        self.resets = 0

    def reset_cache(self):
        self.resets += 1

    def __call__(self, body, turn):
        req = json.loads(body)
        self.live.append((turn, req))
        seen = [m['content'] for m in req['messages'] if m['role'] == 'tool']
        finish = 'stop'
        if self.truncate_drop and turn == 3 and not seen[0]:
            finish = 'length'
            text = '<think>' + 'x' * (req['max_tokens'] - len('<think>'))
        elif self.no_lookup:
            text = 'unknown'
        elif turn <= 2 or (self.recover and turn == 3 and not seen[0]):
            path = 'second' if turn == 2 else 'first'
            text = '<tool_call>' + json.dumps(dict(name='read', arguments=dict(path=path))) + '</tool_call>'
        else:
            text = '251' if any(s.startswith('251') for s in seen) else 'unknown'
        ids = self.tokenizer.encode(render_request(self.tokenizer, req))
        out = self.tokenizer.encode(text) + ([256] if finish == 'stop' else [])
        usage = dict(
            prompt_tokens=len(ids),
            completion_tokens=len(out),
            total_tokens=len(ids) + len(out),
            prompt_tokens_details={'cached_tokens': 0},
        )
        self.generation = dict(
            seed=100 + turn - 1,
            output=text,
            input_ids=ids,
            token_ids=out,
            logprobs=[0] * len(out),
            usage=usage,
            finish_reason=finish,
        )
        return sse(self.name, turn, text, usage, finish)


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'trial'
        self.task = dict(
            task_id='case',
            prompt='Return the code from first.',
            documents={'first': '251', 'second': '912'},
            answer='251',
        )
        self.cfg = settings(dict(id=Deterministic.name), 100, False, 6, 8192, 'off', 0, None)

    def test_late_ablation_and_fresh_inference(self):
        model = Deterministic()
        summary = collect(self.root, [self.task], self.cfg, model)
        self.assertEqual(summary['outcomes'], {'only_target_drop_failed': 1})
        self.assertEqual((summary['live_requests'], summary['replayed_requests']), (6, 6))
        self.assertEqual(model.resets, 4)
        self.assertEqual([n for n, _ in model.live], [1, 2, 3, 3, 3, 3])
        original, full, drop, control = [r for turn, r in model.live if turn == 3]
        self.assertEqual(full, original)
        for wire, idx in [(drop, 3), (control, 5)]:
            expected = deepcopy(full)
            expected['messages'][idx]['content'] = ''
            self.assertEqual(wire, expected)
        rows = lines(self.root / 'turns.jsonl')
        self.assertEqual(len({r['request_id'] for r in rows}), 12)
        self.assertEqual(
            [r['origin'] for r in rows if r['arm'] == 'drop'],
            ['prefix_replay', 'prefix_replay', 'native_mlx'],
        )
        self.assertTrue(rows[-1]['observations'][-1]['masked'])
        turns, comparisons, report = evaluate(self.root, [self.task], self.cfg, model.tokenizer)
        self.assertEqual(
            (rows, lines(self.root / 'comparisons.jsonl'), summary), (turns, comparisons, report)
        )
        verify_signature(self.root, self.root.with_suffix('.pub'), schema=SCHEMA)
        with (self.root / 'turns.jsonl').open('ab') as f:
            f.write(b'\n')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            verify_signature(self.root, self.root.with_suffix('.pub'), schema=SCHEMA)

    def test_immediate_ablation_can_recover_and_control_is_not_invented(self):
        self.task['fork_turn'] = 2
        model = Deterministic(recover=True)
        summary = collect(self.root, [self.task], self.cfg, model)
        self.assertEqual(summary['branches'], 2)
        (result,) = lines(self.root / 'comparisons.jsonl')
        self.assertIsNone(result['fork']['control'])
        self.assertEqual(result['outcome'], 'passed_after_drop')
        self.assertEqual(result['same_call_again'], 1)
        run = self.root / 'evidence/runs/case.drop'
        calls = lines(run / 'tools.jsonl')
        self.assertNotEqual(calls[0]['tool_result_ref'], calls[0]['model_visible_output_ref'])
        self.assertEqual(calls[0]['tool_result_ref'], calls[-1]['model_visible_output_ref'])
        self.assertEqual(
            [m['content'] for m in model.live[-1][1]['messages'] if m['role'] == 'tool'], ['', '912', '251']
        )

    def test_linked_document_names_and_answer_are_not_injected_in_the_first_request(self):
        self.task['entrypoint'] = 'first'
        self.task['documents']['first'] = '251. Include second.'
        model = Deterministic()
        summary = collect(self.root, [self.task], self.cfg, model)
        self.assertEqual(summary['decisions'], 1)
        initial = canonical(model.live[0][1]).decode()
        self.assertIn('first', initial)
        for hidden in ['second', '251', '912']:
            self.assertNotIn(hidden, initial)
        self.assertIn('second', model.live[1][1]['messages'][-1]['content'])
        with self.assertRaisesRegex(ValueError, 'entry document'):
            validate([dict(self.task, entrypoint='unknown')])

    def test_unsolved_runs_are_preserved(self):
        summary = collect(self.root, [self.task], self.cfg, Deterministic(no_lookup=True))
        self.assertEqual(summary['outcomes'], {'source_failed': 1})
        self.assertEqual(summary['branches'], 0)
        self.assertEqual(len(lines(self.root / 'turns.jsonl')), 1)
        with self.assertRaisesRegex(ValueError, 'occupied'):
            collect(self.root, [self.task], self.cfg, Deterministic())

    def test_no_evidence_is_inferred_from_guessing_or_unavailable_request(self):
        guessed = dict(self.task, answer='unknown')
        summary = collect(self.root, [guessed], self.cfg, Deterministic(no_lookup=True))
        self.assertEqual(summary['outcomes'], {'no_eligible_observation': 1})
        missing = dict(self.task, target_call_id='call_4_0')
        too_late = dict(self.task, task_id='short', fork_turn=8)
        summary = collect(self.root.parent / 'missing', [missing, too_late], self.cfg, Deterministic())
        self.assertEqual(summary['outcomes'], {'no_eligible_observation': 2})
        self.assertEqual(summary['branches'], 0)

    def test_sweep_follows_one_receipt_without_rerunning_source(self):
        lock = self.root.parent / 'lock.json'
        lock.write_bytes(canonical({'teacher': self.cfg['teacher']}))
        model = Deterministic()
        model.thinking = True
        with patch('rolo.retention.__main__.LocalModel', return_value=model), patch(
            'rolo.retention.__main__.demo', return_value=[self.task]
        ):
            main(
                [
                    'collect',
                    str(self.root),
                    '--demo',
                    '--lock',
                    str(lock),
                    '--sweep',
                    '--seed',
                    '100',
                    '--max-tokens',
                    '512',
                ]
            )
        summary = json.loads((self.root / 'summary.json').read_text())
        self.assertTrue(all(req['max_tokens'] == 512 for _, req in model.live))
        rows = lines(self.root / 'comparisons.jsonl')
        self.assertEqual((summary['tasks'], summary['decisions'], summary['branches']), (1, 2, 5))
        self.assertEqual(
            [(r['fork']['target'], r['fork']['age_turns']) for r in rows], [('call_1_0', 0), ('call_1_0', 1)]
        )
        turns = lines(self.root / 'turns.jsonl')
        self.assertEqual(sum(t['arm'] == 'source' for t in turns), 3)
        self.assertEqual(len({r['request_id'] for r in turns}), len(turns))

    def test_truncated_branch_does_not_become_a_negative_label(self):
        model = Deterministic(truncate_drop=True)
        summary = collect(self.root, [self.task], self.cfg, model)
        self.assertEqual(summary['truncated_requests'], 1)
        self.assertEqual(summary['outcomes'], {'incomplete_branch': 1})
        last = next(t for t in lines(self.root / 'turns.jsonl') if t['finish_reason'] == 'length')
        self.assertEqual((last['arm'], last['reasoning']), ('drop', 'incomplete'))
        for limit in (0, -1, 8192):
            with self.assertRaisesRegex(ValueError, 'generation limits'):
                settings(self.cfg['teacher'], 100, True, 6, 8192, 'off', 0, None, max_tokens=limit)

    def test_bad_task_ids_and_no_silent_mask(self):
        for bad in ['../bad', '', 'x/y', None, 123]:
            with self.assertRaises(ValueError):
                validate([dict(self.task, task_id=bad)])
        for task in [{}, dict(self.task, inputs={}), dict(self.task, answer='')]:
            with self.assertRaises(ValueError):
                validate([task])
        with self.assertRaises(ValueError):
            validate([self.task, dict(self.task, task_id='CASE')])
        for inputs in ({'../outside': 'eA=='}, {'file': '???'}, {'file': None}):
            with self.assertRaises(ValueError):
                validate(
                    [
                        dict(
                            task_id='task',
                            prompt='Test',
                            inputs=inputs,
                            check=dict(type='exact', answer='ok'),
                        )
                    ]
                )
        mask = dict(from_turn=3, call_id='no-such-tool')
        self.assertEqual(model_view([], 2, mask), [])
        with self.assertRaises(ValueError):
            model_view([], 3, mask)
        with self.assertRaises(ValueError):
            model_view([dict(role='tool', tool_call_id=mask['call_id'])] * 2, 3, mask)

    def test_changed_token_interval_and_off_mode(self):
        self.assertEqual(
            delta([1, 2, 3, 4], [1, 5, 4]), dict(original=[1, 3], changed=[1, 2], removed_tokens=1)
        )
        self.assertEqual(delta([1, 2, 3], [1, 2])['changed'], [2, 2])
        writer = Snapshots(self.root, 'off')
        self.assertEqual(writer.capture('example', None, True), {'status': 'disabled'})
        self.assertFalse(self.root.exists())

    @unittest.skipUnless(find_spec('mlx_lm') and find_spec('mlx'), 'MLX is optional for offline review')
    def test_snapshot_excludes_decode_and_padding_and_enforces_total_budget(self):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        self.root.mkdir()
        x = mx.arange(48, dtype=mx.float32).reshape(1, 2, 6, 4)
        caches = [KVCache(), KVCache()]
        for i, layer in enumerate(caches):
            layer.update_and_fetch(x + i, x + 200 + i)
        model = SimpleNamespace(cache=caches, generation=dict(input_ids=[1, 2, 3, 4]))
        writer = Snapshots(self.root, 'fork', 4096)
        self.assertEqual(writer.capture('skip', model, False)['status'], 'not_selected')
        unsupported = SimpleNamespace(cache=[object()], generation=model.generation)
        self.assertEqual(writer.capture('hybrid', unsupported, True)['status'], 'unsupported_layout')
        one = writer.capture('one', model, True)
        self.assertEqual(writer.remaining, 4096 - one['bytes'])
        verify_snapshot(self.root, 'one', 4, one)
        path = self.root / one['file']
        arrays = mx.load(str(path))
        self.assertTrue(mx.array_equal(arrays['000.K'], x[:, :, :4, :]).item())
        self.assertTrue(mx.array_equal(arrays['001.V'], x[:, :, :4, :] + 201).item())
        writer.remaining = one['tensor_bytes']
        self.assertEqual(writer.capture('header-too-big', model, True)['status'], 'budget_exhausted')
        self.assertEqual(list((self.root / 'kv').iterdir()), [path])
        writer.remaining = 0
        self.assertEqual(writer.capture('too-big', model, True)['status'], 'budget_exhausted')
        with path.open('ab') as stream:
            stream.write(b'x')
        with self.assertRaisesRegex(ValueError, 'KV digest'):
            verify_snapshot(self.root, 'one', 4, one)

    @unittest.skipUnless(os.getenv('ROLO_RETENTION_DOCKER_TESTS'), 'optional production sandbox test')
    def test_real_workspace_replayed_from_same_files(self):
        from rolo.production.session import encode_files
        from rolo.sandbox import image_id

        self.cfg['image'] = image_id()
        self.task['inputs'] = encode_files({k: v.encode() for k, v in self.task.pop('documents').items()})
        self.task['check'] = dict(type='exact', answer=self.task.pop('answer'))
        model = Deterministic()
        summary = collect(self.root, [self.task], self.cfg, model)
        self.assertEqual(summary['outcomes'], {'only_target_drop_failed': 1})
        _, _, offline = evaluate(self.root, [self.task], self.cfg, model.tokenizer)
        self.assertEqual(summary, offline)
