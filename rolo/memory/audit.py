"""Rebuild memory state and score the recorded decisions offline without running a model."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..checks import check_session, require
from ..fetch import sha
from ..inference import render_request, reported_model
from ..responses import completed, request_body, to_sse
from ..storage import Evidence, canonical, lines, read
from .pilot import ARMS, LIMITS, SEED, plan
from .protocol import Ledger, conversation
from .scoring import check_key, classify, summarize


def validate_trial(trial, key):
    require(
        isinstance(trial, dict)
        and isinstance(key, dict)
        and isinstance(trial.get('events'), list)
        and trial['events']
        and isinstance(trial.get('jobs'), list)
        and trial['jobs']
        and isinstance(trial.get('split'), str)
        and trial['split'].strip(),
        'invalid memory plan structure',
    )
    check_key(trial['events'], key)
    events = {e['id']: e for e in trial['events']}
    job_ids = [j.get('id') for j in trial['jobs']]
    require(
        all(isinstance(jid, str) and jid for jid in job_ids) and len(job_ids) == len(set(job_ids)),
        'duplicate or empty memory job ID',
    )
    for job in trial['jobs']:
        require(job.get('event') in events, 'job references unknown event')
        ev = events[job['event']]
        if ev['kind'] == 'notice':
            require(job.get('arm') == 'write', 'notice job must use write arm')
        else:
            require(job.get('arm') in ARMS, 'query job must use a valid evaluation arm')
    for ev in trial['events']:
        if ev['kind'] == 'notice':
            require(sum(j['event'] == ev['id'] for j in trial['jobs']) == 1, 'notice must run once')
        else:
            arms_for_ev = [j['arm'] for j in trial['jobs'] if j['event'] == ev['id']]
            require(sorted(arms_for_ev) == sorted(ARMS), 'query must run across current, history and empty')


def verify_requests(store, requests, teacher, tokenizer, *, remote=False, seed=SEED):
    model_id = teacher['id'] if isinstance(teacher, dict) else teacher
    if remote:
        reported = set()
        history = []
        protocol = teacher.get('protocol', 'chat-completions-sse')
        for turn, row in enumerate(requests, 1):
            req = json.loads(store.get(row['request_ref']))
            gen = json.loads(store.get(row['generation_ref']))
            raw = store.get(row['response_ref'])
            if protocol == 'responses':
                native = request_body(req, history)
                response = completed(store.get(row['upstream_response_ref']))
                require(
                    store.get(row['upstream_request_ref']) == canonical(native)
                    and to_sse(response, turn) == raw,
                    'Responses wire evidence mismatch',
                )
                history = [*native['input'], *response['output']]
            else:
                require(
                    protocol == 'chat-completions-sse' and 'upstream_request_ref' not in row,
                    'unexpected remote memory protocol',
                )
            served = reported_model(raw)
            require(
                gen.get('remote') is True
                and gen.get('turn') == turn
                and gen.get('model') == req['model'] == model_id
                and gen.get('reported_model') == served,
                'remote teacher receipt mismatch',
            )
            if teacher.get('expected_model'):
                require(teacher['expected_model'] == served, 'unconfirmed remote model')
            reported.add(served)
        require(len(reported) == 1, 'response model changed between turns')
        return
    for turn, row in enumerate(requests, 1):
        req = json.loads(store.get(row['request_ref']))
        gen = json.loads(store.get(row['generation_ref']))
        require(req['model'] == model_id and req['stream'] and not gen.get('remote'), 'local teacher')
        require(gen['seed'] == seed + turn - 1, 'seed drift')
        if turn == 1:
            require(row['usage']['prompt_tokens_details']['cached_tokens'] == 0, 'cross-session cache')
        if tokenizer is not None:
            rendered = render_request(tokenizer, req)
            require(tokenizer.encode(rendered, add_special_tokens=False) == gen['input_ids'], 'input tokens')
            ids = gen['token_ids']
            if gen['finish_reason'] == 'stop':
                require(ids[-1] in tokenizer.all_special_ids, 'stop token')
                ids = ids[:-1]
            require(
                tokenizer.decode(ids, clean_up_tokenization_spaces=False) == gen['output'], 'output tokens'
            )


def replay_session(
    store,
    scratch,
    job,
    event,
    trace,
    records,
    teacher,
    tokenizer=None,
    *,
    limits=LIMITS,
    remote=False,
    seed=SEED,
):
    uid = job['id']
    folder = store.root / 'evidence/runs' / uid
    require(all(trace[k] == v for k, v in job.items()), 'plan order ' + uid)
    system, definitions, prompt = conversation(event)
    _, _, requests, calls = check_session(
        store,
        uid,
        system,
        prompt,
        definitions,
        limits,
        tool_source='memory',
    )
    require(
        len(requests) == trace['requests'] <= limits['max_turns'] and len(calls) == trace['calls'],
        'session count ' + uid,
    )
    require('pi_stream_sha256' in read(folder / 'source.json'), 'missing Pi evidence')
    verify_requests(store, requests, teacher, tokenizer, remote=remote, seed=seed)
    # Only deterministic, fixed ledger operations are replayed; the verifier never executes generated code.
    ledger = Ledger(scratch, event, job['arm'], records)
    require(ledger.initial == read(folder / 'initial.json'), 'session start ' + uid)
    store.get(ledger.initial)
    receipts = []
    for row in calls:
        replay, text = ledger.call(row['call_id'], row['name'], row['args'])
        require(all(row[k] == v for k, v in replay.items()), 'tool replay ' + uid)
        store.get(row['after'])
        receipts.append(
            dict(
                name=row['name'],
                args=row['args'],
                request_id=row['request_id'],
                call_id=row['call_id'],
                exit_code=row['exit_code'],
                receipt=json.loads(text),
                delivered_in=row['delivered_in'],
                receipt_sha256=row['tool_result_ref']['sha256'],
            )
        )
    require(read(folder / 'final.json') == ledger.snapshot(), 'final state ' + uid)
    require(
        ledger.submission == trace['submission'] and ledger.written == trace['written'],
        'session state ' + uid,
    )
    return ledger, requests, receipts


def write_row(event, answer, ledger, requests, proof):
    attempts = [
        c for r in requests for c in r['message'].get('tool_calls', []) if c['function']['name'] == 'remember'
    ]
    record = ledger.written
    expected = answer['effect']
    if expected is None:
        correct = not attempts and record is None and proof['last_reply'] == 'SKIP'
    else:
        correct = bool(record and record['effect'] == expected and len(attempts) == 1)
    return dict(
        **event,
        expected_effect=expected,
        record=record,
        correct=correct,
        previous_record=ledger.scope[-1]['source'] if ledger.scope else None,
        proposed_writes=len(attempts),
        blocked_writes=sum(t['exit_code'] != 0 for t in proof['tools']),
        evidence=proof,
    )


def decision_row(event, arm, key, requests, proof, submission):
    order = {r['request_id']: i for i, r in enumerate(requests)}
    post = next((t for t in proof['tools'] if t['name'] == 'post' and not t['exit_code']), None)
    delivered = []
    for tool in proof['tools']:
        if tool['name'] == 'recall' and not tool['exit_code'] and post and tool['delivered_in']:
            if order[tool['delivered_in']] <= order[post['request_id']]:
                delivered.append(tool)
    visible = [r for t in delivered for r in t['receipt']['records']]
    for r in visible:
        require(
            r['project'] == event['project']
            and r['code'] == event['code']
            and r['recorded'] <= event['day']
            and arm != 'empty',
            'scope or control leak',
        )
    expected = key[event['id']]
    return dict(
        case_id=event['id'],
        arm=arm,
        category=event['category'],
        project=event['project'],
        code=event['code'],
        day=event['day'],
        base=event['base'],
        amount=event['amount'],
        expected=expected,
        visible_before_post=[r['source'] for r in visible],
        submission=submission,
        post_request_id=post['request_id'] if post else None,
        **classify(expected, submission, visible, key, bool(delivered)),
        evidence=proof,
    )


def link_outcomes(writes, decisions):
    """Retrospective links are built after all actions, never made available to the acting agent."""
    successors = {w['previous_record']: w['id'] for w in writes if w['record'] and w['previous_record']}
    for w in writes:
        uid = w['id']
        cited = [d for d in decisions if d['submission'] and d['submission']['source'] == uid]
        w['follow_up'] = dict(
            next_version=successors.get(uid),
            applicable_cases=list(
                dict.fromkeys(d['case_id'] for d in decisions if d['expected']['source'] == uid)
            ),
            visible_sessions=[d['evidence']['session'] for d in decisions if uid in d['visible_before_post']],
            cited_sessions=[d['evidence']['session'] for d in cited],
            wrong_citation_sessions=[d['evidence']['session'] for d in cited if not d['correct_citation']],
            grounded_sessions=[
                d['evidence']['session'] for d in cited if d['verdict'] == 'grounded_settlement'
            ],
        )


def evaluate(root, tokenizer=None):
    trial, key = read(root / 'plan.json'), read(root / 'answer_key.json')
    env = read(root / 'environment.json')
    require(
        sha(root / 'plan.json') == env['plan_sha256']
        and sha(root / 'answer_key.json') == env['answer_key_sha256'],
        'plan or key drift',
    )
    if env.get('external_plan'):
        validate_trial(trial, key)
    else:
        require((trial, key) == plan(), 'trial differs from predeclared design')
        check_key(trial['events'], key)
    is_remote = bool(env.get('remote'))
    require(not env['skill'] and not env['thinking'], 'deployment')
    store = Evidence(root)
    for ref in env['code'].values():
        store.get(ref)
    if is_remote:
        require(
            env['teacher'].get('protocol') in ('responses', 'chat-completions-sse')
            and tokenizer is None,
            'remote deployment or unexpected local tokenizer',
        )
    else:
        require(env['provider'] == 'local MLX', 'deployment')
        require(
            json.loads(store.get(env['code']['config/models.lock.json']))['teacher'] == env['teacher'],
            'model provenance',
        )
    limits = env.get('limits', trial.get('limits', LIMITS))
    seed = trial.get('seed', SEED)
    traces = lines(root / 'sessions.jsonl')
    end = read(root / 'collected.json')
    require(len(traces) == len(trial['jobs']) == end['sessions'], 'incomplete trial')
    require(
        {f.name for f in (root / 'evidence/runs').iterdir()} == {j['id'] for j in trial['jobs']},
        'missing or extra sessions',
    )
    events = {e['id']: e for e in trial['events']}
    records, writes, decisions, totals = [], [], [], Counter()
    with TemporaryDirectory(prefix='rolo-recheck-') as tmp:
        scratch = Evidence(Path(tmp))
        for job, trace in zip(trial['jobs'], traces, strict=True):
            event = events[job['event']]
            ledger, requests, receipts = replay_session(
                store,
                scratch,
                job,
                event,
                trace,
                records,
                env['teacher'],
                tokenizer,
                limits=limits,
                remote=is_remote,
                seed=seed,
            )
            proof = dict(
                session=job['id'],
                path='evidence/runs/' + job['id'] + '/requests.jsonl',
                first_request_sha256=requests[0]['request_ref']['sha256'],
                prompt=conversation(event)[2],
                request_ids=[r['request_id'] for r in requests],
                tools=receipts,
                last_reply=requests[-1]['message']['content'],
                stop=requests[-1]['finish_reason'],
            )
            totals.update(
                requests=len(requests),
                tools=len(receipts),
                delivered=sum(t['delivered_in'] is not None for t in receipts),
            )
            for r in requests:
                usage = r.get('usage') or {}
                totals.update(
                    input_tokens=usage.get('prompt_tokens') or 0,
                    output_tokens=usage.get('completion_tokens') or 0,
                )
            if job['arm'] == 'write':
                writes.append(write_row(event, key[event['id']], ledger, requests, proof))
                if ledger.written:
                    records.append(ledger.written)
            else:
                decisions.append(decision_row(event, job['arm'], key, requests, proof, ledger.submission))
    for e in trial['events']:
        if e['kind'] == 'query':
            group = [r for r in decisions if r['case_id'] == e['id']]
            require(
                sorted(r['arm'] for r in group) == sorted(ARMS)
                and len({r['evidence']['first_request_sha256'] for r in group}) == 1,
                'unmatched first requests ' + e['id'],
            )
    link_outcomes(writes, decisions)
    metrics = summarize(writes, decisions)
    metrics['undelivered'] = [
        dict(session=r['evidence']['session'], call_id=t['call_id'], request_id=t['request_id'])
        for r in writes + decisions
        for t in r['evidence']['tools']
        if t['delivered_in'] is None
    ]
    metrics.update(
        sessions=len(traces),
        totals=dict(totals),
        training_performed=False,
        split=trial['split'],
        collection_seconds=round((end['finished_ns'] - env['started_ns']) / 1e9, 2),
    )
    return writes, decisions, metrics
