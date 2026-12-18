"""Zero-dependency demo: scripted tool trajectories and full/drop/control receipt masking.

Runs entirely in-process with a deterministic scripted model and embedded fictional
documents. No Docker, no model weights, no Node, no paid API, no network. The session
runner below writes the same evidence layout as rolo.capture, so the real hard checks
(rolo.checks.check_session via rolo.retention.tasks.inspect_case) and the real masking
comparison logic (rolo.retention.fork via rolo.retention.trial.evaluate) grade the demo.
"""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import time
import unicodedata
import uuid

from . import ROOT
from .capture import decode_response
from .checks import model_view, require
from .inference import parse_generation, render_request, sse
from .retention.fork import Run, arms, decision_points
from .retention.kv import Snapshots
from .retention.tasks import READ, Documents, document_system, inspect_case
from .retention.trial import evaluate, settings
from .storage import Evidence, append, canonical, digest, ms, write


class BytesTokenizer:
    """Byte-level stand-in: one token per byte, deterministic chat rendering."""

    all_special_ids = [256]

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, **kwargs):
        return canonical([messages, kwargs['tools']]).decode()

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


def _version_answer(seen):
    for text in seen:
        for line in text.splitlines():
            if line.startswith('version = '):
                return line.split('=', 1)[1].strip()
    return 'unknown'


def _license_answer(seen):
    match = re.search(r'"license":\s*"([^"]+)"', '\n'.join(seen))
    return match.group(1) if match else 'unknown'


class ScriptedModel:
    """Reads one embedded document per turn, then answers only from visible receipts."""

    name = 'scripted-demo'
    thinking = False
    tokenizer = BytesTokenizer()

    def __init__(self, seed):
        self.seed = seed
        self.policy = None

    def reset_cache(self):
        self.generation = None

    def __call__(self, body, turn):
        req = json.loads(body)
        seen = [m['content'] for m in req['messages'] if m['role'] == 'tool']
        reads = self.policy['reads']
        if turn <= len(reads):
            text = '<tool_call>' + json.dumps(dict(name='read', arguments=dict(path=reads[turn - 1]))) + '</tool_call>'
        else:
            text = self.policy['extract'](seen)
        ids = self.tokenizer.encode(render_request(self.tokenizer, req))
        out = self.tokenizer.encode(text) + [256]
        usage = dict(
            prompt_tokens=len(ids),
            completion_tokens=len(out),
            total_tokens=len(ids) + len(out),
            prompt_tokens_details={'cached_tokens': 0},
        )
        self.generation = dict(
            seed=self.seed + turn - 1,
            output=text,
            input_ids=ids,
            token_ids=out,
            logprobs=[0] * len(out),
            usage=usage,
            finish_reason='stop',
        )
        return sse(self.name, turn, text, usage, 'stop')


def _pad(text, width):
    """Equal byte length with the same newline count keeps masked token deltas equal."""
    require(text.endswith('\n') and len(text) <= width, 'cannot pad document')
    return text[:-1] + ' ' * (width - len(text)) + '\n'


def demo_cases():
    """Two embedded fictional tasks. Answers never depend on mutable repo files."""
    config = 'name = aurora-gateway\nversion = 3.7.2\nregion = cn-north-1\n'
    notes = 'note = weekly build\nstatus = green\nowner = platform-team\n'
    width = max(len(config), len(notes))
    config, notes = _pad(config, width), _pad(notes, width)
    changelog = 'v3.7.2 2026-05-02\n- repair retry loop\n- tune cache hints\n'
    readme = 'aurora-gateway\nsee docs for setup\nchannel: #aurora\n'
    width = max(len(changelog), len(readme))
    changelog, readme = _pad(changelog, width), _pad(readme, width)
    manifest = '{"name": "aurora-gateway", "license": "MIT"}\n'
    return [
        (
            dict(
                task_id='config-version',
                documents={'app.cfg': config, 'notes.txt': notes},
                answer='3.7.2',
                prompt='Use the read tool to inspect app.cfg first and notes.txt second, one per turn. '
                'Which version is configured in app.cfg? Reply only with the version number.',
            ),
            dict(reads=['app.cfg', 'notes.txt'], extract=_version_answer),
        ),
        (
            dict(
                task_id='license-check',
                documents={'changelog.txt': changelog, 'readme.txt': readme, 'manifest.json': manifest},
                answer='MIT',
                prompt='Use the read tool to inspect changelog.txt, then readme.txt, then manifest.json, '
                'one per turn. Which license does manifest.json declare? Reply only with the license identifier.',
            ),
            dict(reads=['changelog.txt', 'readme.txt', 'manifest.json'], extract=_license_answer),
        ),
    ]


def run_session(root, task, model, limits, mask, source, fork_turn, snapshots, arm):
    """Pure-Python replacement for the Pi loop. Writes the evidence layout check_session expects."""
    name = task['task_id'] + '.' + arm
    folder = root / 'evidence' / 'runs' / name
    folder.mkdir(parents=True)
    store = Evidence(folder)
    system = document_system(task)
    box = Documents(store, task['documents'])
    write(folder / 'context.json', dict(system=system, tools=[READ], limits=limits, model=model.name))
    write(folder / 'task.json', task)
    write(folder / 'initial.json', box.initial)
    model.reset_cache()
    declarations = [dict(type='function', function=READ)]
    history = [dict(role='system', content=system), dict(role='user', content=task['prompt'])]
    journal = []

    def emit(event):
        journal.append(dict(source_id='pi', source_seq=len(journal) + 1, at=int(time.time() * 1000), event=event))

    emit(dict(type='agent_start'))
    for message in history:
        emit(dict(type='message_end', message=dict(message)))
    requests, tools, visible, trace, paths = [], [], {}, [], {}
    for turn in range(1, limits['max_turns'] + 1):
        messages = model_view(history, turn, mask)
        body = dict(
            model=model.name,
            messages=messages,
            tools=declarations,
            stream=True,
            temperature=limits['temperature'],
            top_p=limits['top_p'],
            top_k=limits['top_k'],
            max_tokens=limits['max_tokens'],
        )
        uid = f'{name}-r{turn}'
        start = time.monotonic()
        record = dict(
            request_id=uid,
            attempt_id=uid + '-a1',
            source_id='proxy',
            source_seq=turn,
            request_ref=store.put(canonical(body), 'application/json'),
            skill_in_request=False,
            started_ns=time.time_ns(),
        )
        append(folder / 'dispatch.jsonl', record)
        for message in messages:
            if message['role'] == 'tool':
                visible.setdefault(message['tool_call_id'], (store.put(message['content']), uid))
        replay = source is not None and turn < fork_turn
        if replay:
            raw = source.store.get(source.requests[turn - 1]['response_ref'])
        else:
            raw = model(canonical(body), turn)
        message, reason, usage = decode_response(raw)
        if replay:
            generation = dict(
                source.load(turn, 'generation_ref'),
                origin='prefix_replay',
                replay_of=source.requests[turn - 1]['request_id'],
                kv={'status': 'replayed'},
            )
        else:
            generation = dict(
                model.generation,
                origin='native_mlx',
                kv=snapshots.capture(uid, model, turn == fork_turn),
            )
        record.update(
            status_code=200,
            response_ref=store.put(raw, 'text/event-stream'),
            elapsed_ms=ms(start),
            parse_error=parse_generation(generation['output'], turn, generation['finish_reason'])[3],
            message=message,
            finish_reason=reason,
            usage=usage,
            reasoning='absent',
            generation_ref=store.put(generation),
        )
        requests.append(record)
        append(folder / 'requests.jsonl', record)
        calls = message.get('tool_calls', [])
        emit(dict(
            type='message_end',
            message=dict(
                role='assistant',
                content=[dict(type='text', text=message['content'])]
                + [
                    dict(type='toolCall', id=c['id'], name=c['function']['name'],
                         arguments=json.loads(c['function']['arguments']))
                    for c in calls
                ],
            ),
        ))
        history.append({**message, 'content': message['content'] or None})
        trace.append(dict(
            turn=turn,
            visible=[
                dict(call_id=m['tool_call_id'], document=paths.get(m['tool_call_id']),
                     chars=len(m['content']), masked=m['content'] == '')
                for m in messages if m['role'] == 'tool'
            ],
            action=('read(' + json.loads(calls[0]['function']['arguments'])['path'] + ')')
            if calls else 'answer: ' + message['content'],
        ))
        for call in calls:
            function = call['function']
            args = json.loads(function['arguments'])
            row, text = box.call(call_id=call['id'], name=function['name'], args=args)
            row.update(
                request_id=uid, attempt_id=record['attempt_id'], source_id='sandbox', source_seq=len(tools) + 1
            )
            append(folder / 'executions.jsonl', row)
            tools.append(row)
            paths[call['id']] = args.get('path')
            emit(dict(
                type='message_end',
                message=dict(
                    role='toolResult', toolCallId=call['id'], toolName=function['name'],
                    content=[dict(type='text', text=text)],
                    details={'exitCode': row['exit_code']}, isError=bool(row['exit_code']),
                ),
            ))
            history.append(dict(role='tool', content=text, tool_call_id=call['id']))
        if not calls:
            break
    emit(dict(type='agent_end'))
    for row in tools:
        ref, request_id = visible.get(row['call_id'], (None, None))
        row.update(model_visible_output_ref=ref, delivered_in=request_id)
        append(folder / 'tools.jsonl', row)
    stream = b''.join(canonical(item) + b'\n' for item in [*journal, dict(end=True, emitted=len(journal))])
    (folder / 'pi-stream.jsonl').write_bytes(stream)
    for n, item in enumerate(journal, 1):
        append(folder / 'events.jsonl', dict(capture_seq=n, **item))
    write(folder / 'source.json', dict(
        pi=len(journal), proxy=len(requests), sandbox=len(tools), pi_stream_sha256=digest(stream)
    ))
    write(folder / 'result.json', dict(
        task_id=task['task_id'], final=box.initial, requests=len(requests),
        tools=len(tools), finish=requests[-1]['finish_reason'],
    ))
    run = Run(*inspect_case(folder, task, model.name, limits, None, regrade=False))
    return run, trace


EXPLANATIONS = {
    'only_target_drop_failed': (
        '遮掉目标回执后模型答错，而遮掉等长的无关回执仍能答对：关键信息确实由目标回执携带，'
        '失败不能归因于输入变短或位置变化。'
    ),
    'passed_after_drop': (
        '三种条件都通过：被遮的回执不含答案所需信息，关键信息在另一条仍然可见的回执里。'
        '这说明遮回执本身不必然导致失败，失败要归因到具体信息。'
    ),
}


def _reply(run):
    return run.requests[-1]['message']['content']


def _cell(text, width):
    """Pad to a display width so CJK cells line up in the terminal table."""
    shown = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in text)
    return text + ' ' * max(0, width - shown)


def execute(out):
    """Run both demo tasks, grade with the real retention pipeline, return a report dict."""
    require(not out.exists() and not out.is_symlink(), 'refusing to overwrite output')
    cases = demo_cases()
    tasks = [task for task, _ in cases]
    cfg = settings(dict(id=ScriptedModel.name), 100, False, 6, 8192, 'off', 0, None)
    out.mkdir(parents=True)
    (out / '.gitignore').write_text('*\n')
    write(out / 'settings.json', cfg)
    write(out / 'tasks.json', tasks)
    snapshots = Snapshots(out, 'off', 0)
    model = ScriptedModel(cfg['session_seed'])
    entries = []
    for task, policy in cases:
        model.policy = policy
        source, trace = run_session(out, task, model, cfg['limits'], None, None, None, snapshots, 'source')
        require(source.passed, 'demo source run failed: ' + task['task_id'])
        (plan,) = decision_points(source, task, model.tokenizer, cfg)
        documents = {c['call_id']: c['args']['path'] for c in source.calls}
        branches = {}
        for arm, mask in arms(plan).items():
            limits = dict(cfg['limits'])
            if mask:
                limits['observation_mask'] = mask
            run, _ = run_session(out, task, model, limits, mask, source, plan['turn'], snapshots, arm)
            branches[arm] = run
        entries.append(dict(
            task_id=task['task_id'],
            prompt=task['prompt'],
            documents=list(task['documents']),
            answer=task['answer'],
            trace=trace,
            fork=dict(
                turn=plan['turn'],
                target_call_id=plan['target'],
                target_document=documents[plan['target']],
                control_call_id=plan['control'],
                control_document=documents.get(plan['control']),
                removed_tokens=plan['candidates'][plan['target']]['removed_tokens'],
                control_token_diff=plan.get('control_token_diff'),
            ),
            source=dict(reply=_reply(source), checks=source.checks, passed=source.passed),
            arms={
                arm: dict(reply=_reply(run), checks=run.checks, passed=run.passed)
                for arm, run in branches.items()
            },
        ))
    # Re-inspect every session offline: hard session checks, prefix drift checks, grading.
    turns, comparisons, summary = evaluate(out, tasks, cfg, model.tokenizer)
    for name, rows in [('turns', turns), ('comparisons', comparisons)]:
        with (out / (name + '.jsonl')).open('xb') as f:
            for row in rows:
                f.write(canonical(row) + b'\n')
    write(out / 'summary.json', summary)
    outcomes = {row['task_id']: row['outcome'] for row in comparisons}
    for entry in entries:
        entry['outcome'] = outcomes[entry['task_id']]
        entry['explanation'] = EXPLANATIONS.get(entry['outcome'], '见 comparisons.jsonl 的 outcome 字段。')
    report = dict(out=str(out), summary=summary, tasks=entries)
    write(out / 'demo_report.json', report)
    return report


def _print_report(report):
    print('ROLO demo · 本地 mock 工具轨迹与回执屏蔽对照（零 Docker / 零权重 / 零 Node / 零网络）')
    for entry in report['tasks']:
        print()
        print(f"== 任务 {entry['task_id']} ==")
        print('① 任务与轨迹摘要（source 原始运行）')
        print('  问题: ' + entry['prompt'])
        print('  文档: ' + ', '.join(entry['documents']))
        for step in entry['trace']:
            seen = ', '.join(
                v['document'] + ('(已遮空)' if v['masked'] else f"({v['chars']} 字符)")
                for v in step['visible']
            ) or '无'
            print(f"  第{step['turn']}轮 可见回执: {seen} | 动作: {step['action']}")
        print('② 硬判分（check_session 会话核对 + exact_answer）')
        for arm in ['source', 'full', 'drop', 'control']:
            result = entry['source'] if arm == 'source' else entry['arms'].get(arm)
            if result is None:
                continue
            for name, ok in result['checks'].items():
                print(f"  {arm:<7} {name}: {'通过' if ok else '失败'} | 期望 {entry['answer']!r} 实际 {result['reply']!r}")
        fork = entry['fork']
        print(f"③ 回执屏蔽对照（第{fork['turn']}轮分叉，目标 {fork['target_document']} 回执，"
              f"对照 {fork['control_document']} 回执，净减少 {fork['removed_tokens']} token，"
              f"长度差 {fork['control_token_diff']}）")
        print('  ' + _cell('条件', 10) + _cell('被遮回执', 18) + _cell('模型答案', 14) + 'exact_answer')
        masked_by = {'full': '无', 'drop': fork['target_document'], 'control': fork['control_document']}
        for arm in ['full', 'drop', 'control']:
            result = entry['arms'].get(arm)
            if result is None:
                continue
            verdict = '通过' if result['passed'] else '失败'
            print('  ' + _cell(arm, 10) + _cell(masked_by[arm], 18) + _cell(result['reply'], 14) + verdict)
        print('  outcome: ' + entry['outcome'])
        print('  解释: ' + entry['explanation'])
    print()
    summary = report['summary']
    print(f"汇总: {summary['tasks']} 个任务, {summary['branches']} 个分支, "
          f"{summary['live_requests']} 次新推理, {summary['replayed_requests']} 次前缀回放")
    print('产物路径:')
    out = Path(report['out'])
    for name in ['demo_report.json', 'summary.json', 'comparisons.jsonl', 'turns.jsonl', 'settings.json', 'tasks.json']:
        print('  ' + str(out / name))
    print('  证据目录: ' + str(out / 'evidence' / 'runs'))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=None, help='fresh output directory (default: artifacts/demo/run-*)')
    cli.add_argument('--json', action='store_true', help='print the machine-readable report instead of sections')
    args = cli.parse_args(argv)
    out = args.out
    if out is None:
        base = ROOT / 'artifacts' / 'demo'
        base.mkdir(parents=True, exist_ok=True)
        out = base / ('run-' + uuid.uuid4().hex[:8])
    quiet = io.StringIO()
    with redirect_stdout(quiet):
        report = execute(out)
    if args.json:
        print(canonical(report).decode())
    else:
        _print_report(report)
    return report


if __name__ == '__main__':
    main()