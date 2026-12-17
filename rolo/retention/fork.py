"""Replay an exact prefix, then let the same agent act again with a cold cache."""

from dataclasses import dataclass
import json

from ..checks import model_view, require
from ..inference import render_request


@dataclass
class Run:
    store: object
    requests: list
    calls: list
    checks: dict

    @property
    def passed(self):
        return self.completed and all(self.checks.values())

    @property
    def completed(self):
        last = self.requests[-1]
        return not last.get('parse_error') and last['finish_reason'] == 'stop'

    def load(self, turn, field):
        return json.loads(self.store.get(self.requests[turn - 1][field]))


def masked(req, turn, intervention):
    return dict(req, messages=model_view(req['messages'], turn, intervention))


def delta(original, other):
    """Half-open changed input windows, including any tokenizer boundary merges."""
    start = 0
    while start < min(len(original), len(other)) and original[start] == other[start]:
        start += 1
    end, alt = len(original), len(other)
    while end > start and alt > start and original[end - 1] == other[alt - 1]:
        end -= 1
        alt -= 1
    return {'original': [start, end], 'changed': [start, alt], 'removed_tokens': len(original) - len(other)}


def choose(source, task, tokenizer, thinking):
    """Choose an actually delivered receipt and, when available, an equal-token control."""
    turn = task.get('fork_turn', len(source.requests))
    if not 2 <= turn <= len(source.requests):
        return None
    req = source.load(turn, 'request_ref')
    original = source.load(turn, 'generation_ref')['input_ids']
    eligible = {}
    for call in source.calls:
        cid = call['call_id']
        if (
            call['exit_code']
            or not call['delivered_in']
            or not call['tool_result_ref']['bytes']
            or not any(m.get('tool_call_id') == cid for m in req['messages'])
        ):
            continue
        view = masked(req, turn, dict(call_id=cid, from_turn=turn))
        text = render_request(tokenizer, view, thinking=thinking)
        changed = tokenizer.encode(text, add_special_tokens=False)
        if original != changed:
            eligible[cid] = delta(original, changed)
    if not eligible:
        return None
    # Default to the oldest usable observation. Never use success labels to pick a control.
    target = task.get('target_call_id', next(iter(eligible)))
    if target not in eligible:
        return None
    control = next(
        (
            cid
            for cid, difference in eligible.items()
            if cid != target and difference['removed_tokens'] == eligible[target]['removed_tokens']
        ),
        None,
    )
    receipt = next(c for c in source.calls if c['call_id'] == target)
    delivered = next(r['source_seq'] for r in source.requests if r['request_id'] == receipt['delivered_in'])
    return dict(
        turn=turn,
        request_id=source.requests[turn - 1]['request_id'],
        target=target,
        delivered_turn=delivered,
        age_turns=turn - delivered,
        control=control,
        candidates=eligible,
    )


def decision_points(source, task, tokenizer, cfg):
    """Keep the target constant across time. A sweep shares one real source trajectory."""
    if not source.passed:
        return []
    last = choose(source, task, tokenizer, cfg['thinking'])
    if not last or not cfg.get('sweep'):
        return [last] if last else []
    points = []
    for turn in range(last['delivered_turn'], last['turn']):
        at_turn = dict(task, fork_turn=turn, target_call_id=last['target'])
        point = choose(source, at_turn, tokenizer, cfg['thinking'])
        if point:
            points.append(point)
    return [*points, last]


def arms(plan):
    result = {'full': None, 'drop': dict(from_turn=plan['turn'], call_id=plan['target'])}
    if plan['control'] is not None:
        result['control'] = dict(from_turn=plan['turn'], call_id=plan['control'])
    return result


class Driver:
    """One Pi session. Earlier responses are playback; no original suffix is ever supplied."""

    def __init__(self, model, uid, snapshots, source=None, fork_turn=None, mask=None):
        self.model, self.name = model, model.name
        self.thinking = model.thinking
        self.uid, self.snapshots = uid, snapshots
        self.source, self.fork_turn, self.mask = source, fork_turn, mask
        self.generation = None
        model.reset_cache()

    def __call__(self, body, turn):
        if self.source is not None and turn <= self.fork_turn:
            original = self.source.requests[turn - 1]
            req = self.source.load(turn, 'request_ref')
            require(json.loads(body) == masked(req, turn, self.mask), 'fork input drift')
            if turn < self.fork_turn:
                self.generation = dict(
                    self.source.load(turn, 'generation_ref'),
                    origin='prefix_replay',
                    replay_of=original['request_id'],
                    kv={'status': 'replayed'},
                )
                return self.source.store.get(original['response_ref'])
        raw = self.model(body, turn)
        info = self.snapshots.capture(f'{self.uid}-r{turn}', self.model, turn == self.fork_turn)
        self.generation = dict(self.model.generation, origin='native_mlx', kv=info)
        return raw


def compare_prefix(source, run, plan, mask):
    """Fail closed on drift of a response, tool receipt or environment at the fork."""
    turn = plan['turn']
    require(len(run.requests) >= turn, 'branch stopped before fork')
    for n in range(1, turn + 1):
        req = source.load(n, 'request_ref')
        require(run.load(n, 'request_ref') == masked(req, n, mask), 'fork request mismatch')
        if n < turn:
            expected = source.requests[n - 1]
            require(run.requests[n - 1]['response_ref'] == expected['response_ref'], 'prefix response drift')
            require(
                run.load(n, 'generation_ref')
                == dict(
                    source.load(n, 'generation_ref'),
                    origin='prefix_replay',
                    replay_of=expected['request_id'],
                    kv={'status': 'replayed'},
                ),
                'prefix generation drift',
            )

    def prefix(value):
        ids = {r['request_id'] for r in value.requests[: turn - 1]}
        fields = ('call_id', 'name', 'args', 'exit_code', 'before', 'after', 'tool_result_ref')
        return [[c[k] for k in fields] for c in value.calls if c['request_id'] in ids]

    require(prefix(source) == prefix(run), 'prefix tool or state drift')
    old = source.load(turn, 'generation_ref')['input_ids']
    new = run.load(turn, 'generation_ref')['input_ids']
    if mask is None:
        require(new == old, 'full branch prompt changed')
    else:
        require(delta(old, new) == plan['candidates'][mask['call_id']], 'masked token window changed')


def describe(run, fork_turn):
    requests = run.requests[(fork_turn or 1) - 1 :]
    ids = {r['request_id'] for r in requests}
    return dict(
        passed=run.passed,
        completed=run.completed,
        finish_reason=requests[-1]['finish_reason'],
        checks=run.checks,
        requests=len(requests),
        calls=sum(c['request_id'] in ids for c in run.calls),
        prompt_tokens=sum(r['usage']['prompt_tokens'] for r in requests),
        completion_tokens=sum(r['usage']['completion_tokens'] for r in requests),
        cached_tokens=sum(r['usage']['prompt_tokens_details']['cached_tokens'] for r in requests),
    )


def comparison(task, source, plan, branches):
    row = dict(
        task_id=task['task_id'],
        source=describe(source, None),
        fork=plan,
        branches={k: describe(b, plan['turn']) for k, b in branches.items()},
    )
    if not source.passed:
        return dict(row, outcome='source_failed')
    if plan is None:
        return dict(row, outcome='no_eligible_observation')
    full, drop = branches['full'], branches['drop']
    target = next(c for c in source.calls if c['call_id'] == plan['target'])
    later = {r['request_id'] for r in drop.requests[plan['turn'] - 1 :]}
    row['same_call_again'] = sum(
        c['request_id'] in later
        and c['name'] == target['name']
        and c['args'] == target['args']
        and not c['exit_code']
        for c in drop.calls
    )
    row['first_action_changed'] = (
        full.requests[plan['turn'] - 1]['message'] != drop.requests[plan['turn'] - 1]['message']
    )
    if not all(run.completed for run in branches.values()):
        outcome = 'incomplete_branch'
    elif not full.passed:
        outcome = 'baseline_not_reproduced'
    elif drop.passed:
        outcome = 'passed_after_drop'
    elif 'control' not in branches:
        outcome = 'failed_after_drop_unmatched'
    elif not branches['control'].passed:
        outcome = 'both_drops_failed'
    else:
        outcome = 'only_target_drop_failed'
    return dict(row, outcome=outcome)
