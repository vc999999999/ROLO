"""Construct private review views. No training set is promoted by this pilot."""

import argparse
import json
import os
from pathlib import Path
import time
from . import MODELS
from .checks import check_generation, detached, reconcile, require, snapshot_gaps
from .fetch import sha
from .labels import method_issue, render, superseded_outputs, targets
from .replay import replay
from .sandbox import image_id
from .storage import Evidence, append, canonical, digest, lines, read, write


def load_tokenizer(lock, directory):
    from transformers import AutoTokenizer

    for name, expected in lock['sha256'].items():
        if 'safetensors' not in name:
            require(sha(directory / name) == expected, 'tokenizer mismatch ' + name)
    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)


def ledger(root):
    plan = read(root / 'plan.json')
    jobs = plan['jobs']
    traces = lines(root / 'traces.jsonl')
    require(len(traces) == read(root / 'collected.json')['attempts'] == len(jobs) > 0, 'attempt count')
    require(len({t['trace_id'] for t in traces}) == len(traces), 'duplicate trace')
    task_rows = lines(root / 'tasks.jsonl')
    tasks = {t['task_id']: t for t in task_rows}
    require(len(task_rows) == len(tasks), 'duplicate task')
    require(
        len({t['template_id'] for t in task_rows}) == len({t['split'] for t in task_rows}) == 1,
        'P0 requires one template and split',
    )
    require(len({t['input_sha256'] for t in task_rows}) == len(task_rows), 'duplicate workbook')
    reps = plan.get('repetitions', 1)
    require(len(jobs) == 2 * reps * len(tasks) == len({j['job_id'] for j in jobs}), 'job count')
    require(
        {(j['task_id'], j['arm']) for j in jobs} == {(k, a) for k in tasks for a in ['with', 'without']},
        'missing arm',
    )
    for job, t in zip(jobs, traces):
        require(all(t[k] == v for k, v in job.items()), 'plan mismatch')
    gates = lines(root / 'gates.jsonl')
    require(len(gates) == len(tasks) and {g['task_id'] for g in gates} == set(tasks), 'gate coverage')
    for g in gates:
        require(
            g['passed']
            and len(g['cases']) == 10
            and sum(c['expected'] == 'pass' for c in g['cases']) == 2
            and all(c['expected'] == c['result']['verdict'] for c in g['cases']),
            'grading gate',
        )
    return tasks, traces


def metrics(traces):
    by_arm = {}
    for arm in ('with', 'without'):
        sample = [r for r in traces if r['arm'] == arm]
        counts = {k: sum(r['verdict'] == k for r in sample) for k in ('pass', 'fail', 'ungraded')}
        graded = counts['pass'] + counts['fail']
        by_arm[arm] = {
            **counts,
            'started': len(sample),
            'injected': sum(t['usage'] == 'injected' for t in sample),
            'rate_graded': counts['pass'] / graded if graded else None,
        }
    a, b = by_arm['with'], by_arm['without']
    full = not (a['ungraded'] or b['ungraded'])
    diff = round((a['rate_graded'] - b['rate_graded']) * 100, 6) if full else None
    sums = {
        k: sum(t.get(k, 0) for t in traces)
        for k in (
            'input_tokens',
            'output_tokens',
            'elapsed_ms',
            'inference_ms',
            'setup_ms',
            'grading_ms',
            'tools_ms',
            'requests',
            'tools',
        )
    }
    return dict(
        attempts=len(traces),
        by_arm=by_arm,
        lift_pp=diff,
        exploratory_positive=bool(full and a['pass'] > b['pass']),
        totals=sums,
        cost_usd=None,
        cost_basis='local MLX, no paid API. Energy and equipment costs unknown.',
    )


def trajectory_rows(store, trace, requests, steps):
    executed = {c['call_id'] for c in steps}
    for r in requests:
        gen = json.loads(store.get(r['generation_ref']))
        error = check_generation(gen, r) if 'output' in gen else None
        yield dict(
            trace_id=trace['trace_id'],
            request_id=r['request_id'],
            attempt_id=r['attempt_id'],
            input_ref=r['request_ref'],
            response_ref=r['response_ref'],
            assistant=r['message'],
            tools=[c for c in steps if c['request_id'] == r['request_id']],
            rejected_by_pi=[c['id'] for c in r['message'].get('tool_calls', []) if c['id'] not in executed],
            finish_reason=r['finish_reason'],
            parse_error=error,
            skill_in_request=r['skill_in_request'],
            usage=r['usage'],
        )


def build_review(store, tokenizer, task, trace, skill, image):
    folder = store.root / 'evidence/runs' / trace['trace_id']
    history, tools, reqs, steps = reconcile(store, trace, task, skill)
    trial = dict(
        trace_id=trace['trace_id'],
        task_id=task['task_id'],
        arm=trace['arm'],
        usage=trace['usage'],
        verdict=trace['verdict'],
        replay_status='not_run',
        eligibility={'evidence': 'accepted', 'training': 'review', 'publication': 'rejected'},
        reason='private collection pilot, no training or publication clearance',
    )
    trajectory = store.root / 'trajectories' / (trace['trace_id'] + '.jsonl')
    reply = read(folder / 'reply_audit.json')
    labels, actions = targets(history, steps, reply['status'], superseded=superseded_outputs(store, steps))
    errors = []
    for row in trajectory_rows(store, trace, reqs, steps):
        append(trajectory, row)
        if row['parse_error']:
            errors.append(dict(request_id=row['request_id'], reason=row['parse_error']))
    trial['parse_errors'] = errors
    passed = trace['verdict'] == 'pass' and trace['execution'] == 'completed' and not errors
    issue = method_issue(task, steps) if passed else None
    if issue:
        trial.update(method_issue=issue, reason=issue)
        trial['eligibility']['training'] = 'rejected'
    for action in actions:
        if (not passed or issue) and action['kind'] == 'valid':
            action['kind'] = 'unknown'
            if issue:
                action['reason'] = issue
    append(
        store.root / 'quality/actions.jsonl',
        dict(
            trace_id=trace['trace_id'],
            actions=actions,
            repair_kind='seeded' if passed else 'none',
            self_repair='unassessed' if passed and any(a['kind'] == 'error' for a in actions) else 'none',
        ),
    )
    gaps = snapshot_gaps(store, folder)
    if gaps:
        trial.update(reason='nonrecoverable state', gaps=gaps)
        trial['eligibility'].update(training='rejected', evidence='review')
        return trial
    if not passed:
        trial.update(reason='malformed tool output' if errors else 'incomplete or unsuccessful artifact')
        trial['eligibility']['training'] = 'rejected'
        return trial
    if len(steps) != len(actions):
        trial.update(reason='Pi rejected an action before execution', replay_status='rejected')
        trial['eligibility']['training'] = 'rejected'
        return trial
    if trace['arm'] == 'without':
        trial.update(reason=issue or 'no-Skill control only')
        return trial
    if trace['usage'] != 'injected':
        trial.update(reason='Skill not injected')
        trial['eligibility']['training'] = 'rejected'
        return trial
    try:
        messages, rebuilt = detached(history, tools, skill, read(store.root / 'profile.json')['system'])
    except ValueError as exc:
        trial.update(replay_status='rejected', reason=str(exc))
        trial['eligibility']['training'] = 'rejected'
        return trial
    record = replay(store, image, task, trace, steps, messages)
    append(folder / 'replay.jsonl', record)
    trial.update(replay_status=record['replay_status'], replay_ms=record['elapsed_ms'])
    if record['replay_status'] != 'passed':
        trial.update(reason=record['reason'])
        trial['eligibility']['training'] = 'rejected'
        return trial
    if issue:
        return trial
    sid = trace['trace_id'] + '-s0'
    if not labels['target_call_ids']:
        trial.update(reason='requires manual action review')
        return trial
    try:
        tokens = render(tokenizer, messages, rebuilt, labels)
    except ValueError as exc:
        trial.update(reason=str(exc))
        return trial
    sample = dict(
        sample_id=sid,
        trace_id=trace['trace_id'],
        task_id=task['task_id'],
        template_id=task['template_id'],
        split=task['split'],
        fixture=read(store.root / 'plan.json')['fixture'],
        view='skill_distilled',
        skill_type='knowledge_sop',
        requires_original_skill=False,
        messages=messages,
        tools=rebuilt,
        eligibility='review',
    )
    review = store.root / 'review'
    append(review / 'samples.jsonl', sample)
    append(review / 'supervision.jsonl', dict(sample_id=sid, **labels))
    append(review / 'tokens.jsonl', dict(sample_id=sid, **tokens))
    append(
        review / 'lineage.jsonl',
        dict(
            sample_id=sid,
            trace_id=trace['trace_id'],
            transform_kind=record['transform_kind'],
            transform_version=record['transform_version'],
            removed=['system.skill_suffix'],
            replay_status='passed',
            request_ids=[r['request_id'] for r in reqs],
            input_hash=digest(canonical(messages)),
            action_hash=digest(canonical([s['args'] for s in steps])),
        ),
    )
    trial.update(
        sample_id=sid,
        supervised_tokens=tokens['supervised_tokens'],
        terminal_supervised=labels['terminal_supervised'],
    )
    return trial


def audit(root):
    store = Evidence(root)
    tasks, traces = ledger(root)
    require(not (root / 'manifest.json').exists(), 'sealed package')
    sources = read(root / 'sources.json')
    skill = store.get(sources['skill']['content_ref']).decode()
    image = read(root / 'environment.json')['image']
    require(image_id() == image, 'sandbox image drift')
    tokenizer = load_tokenizer(sources['tokenizer'], MODELS / 'student')
    (root / 'quality').mkdir()
    report = metrics(traces)
    rows = []
    for t in traces:
        row = build_review(store, tokenizer, tasks[t['task_id']], t, skill, image)
        rows.append(row)
        append(root / 'quality/decisions.jsonl', row)
        print(
            t['job_id'],
            t['arm'],
            t['verdict'],
            row['replay_status'],
            row.get('sample_id', row['reason']),
            flush=True,
        )
    sample_count = sum('sample_id' in r for r in rows)
    report.update(
        review_samples=sample_count,
        method_exclusions=sum('method_issue' in r for r in rows),
        training_samples=0,
        terminal_supervised=sum(bool(r.get('terminal_supervised')) for r in rows),
        review_rate=sample_count / len(traces),
        mean_attempt_ms=report['totals']['elapsed_ms'] / len(traces),
        malformed_tool_outputs=sum(len(r['parse_errors']) for r in rows),
        replay_passed=sum(r['replay_status'] == 'passed' for r in rows),
        replay_ms=sum(r.get('replay_ms', 0) for r in rows),
        grading_gate_ms=sum(r['elapsed_ms'] for r in lines(root / 'gates.jsonl')),
        supervised_tokens=sum(r.get('supervised_tokens', 0) for r in rows),
        scope='P0 collection only; descriptive pilot; student training and transfer not tested',
        finished_ns=time.time_ns(),
    )
    write(root / 'quality/metrics.json', report)
    print(json.dumps(report, indent=2))


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    audit(parser.parse_args(argv).batch)


if __name__ == '__main__':
    main()
