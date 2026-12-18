"""Replay an exact prefix, then let the same agent act again with a cold cache."""

from dataclasses import dataclass
import json
import posixpath
import re
import shlex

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


def valid_tolerance(tolerance):
    return (type(tolerance) is int and tolerance >= 0) or (
        type(tolerance) is float and 0.0 <= tolerance < 1.0
    )


def _normalize_resource(raw):
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip('\'"`')
    if not cleaned or cleaned.startswith('-') or '://' in cleaned:
        return None
    for prefix in ('/state/work/', '/state/'):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    if cleaned.startswith('/'):
        return None
    norm = posixpath.normpath(cleaned)
    if norm in ('', '..') or norm.startswith('../'):
        return None
    return norm


def _text_tokens(text):
    try:
        parts = shlex.split(text)
    except ValueError:
        parts = text.split()
    tokens = list(parts)
    tokens.extend(m.group(1) for m in re.finditer(r"""['"]([A-Za-z0-9_./-]+)['"]""", text))
    return tokens


def _read_resources(call):
    name = call['name']
    args = call.get('args') or {}
    if name == 'write':
        return set()
    if name in ('read', 'grep', 'ls', 'openpyxl', 'edit') and 'path' in args:
        norm = _normalize_resource(args['path'])
        if norm is None or (norm == '.' and name != 'ls'):
            return set()
        return {norm}
    text = args.get('command') if name == 'bash' else args.get('script') if name == 'python' else None
    if not text:
        return set()
    skip = {
        'bash', 'sh', 'python', 'python3', 'cat', 'head', 'tail', 'sed', 'awk', 'grep', 'rg', 'ls',
        'find', 'less', 'more', 'wc', 'sort', 'uniq', 'cut', 'tr', 'echo', 'printf', 'cd', 'pwd',
        'true', 'false', 'test', 'import', 'from', 'open', 'print', 'with', 'as', 'in', 'for',
    }
    found = set()
    for tok in _text_tokens(text):
        if tok in skip or not re.fullmatch(r'[A-Za-z0-9_./-]+', tok):
            continue
        norm = _normalize_resource(tok)
        if norm and norm != '.':
            found.add(norm)
    return found


def count_resource_reaccess(target_call, later_ids, calls):
    target_resources = _read_resources(target_call)
    if not target_resources:
        return 0
    total = 0
    for c in calls:
        if c['request_id'] not in later_ids or c['exit_code']:
            continue
        if target_resources.intersection(_read_resources(c)):
            total += 1
    return total


def choose(source, task, tokenizer, thinking, tolerance=0, *, extended=False):
    """Choose an actually delivered receipt and, when available, an equal- or within-tolerance-token control."""
    require(valid_tolerance(tolerance), 'invalid control tolerance')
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
    target_removed = eligible[target]['removed_tokens']
    max_diff = tolerance if type(tolerance) is int else abs(target_removed) * tolerance
    best = None
    for idx, (cid, difference) in enumerate(eligible.items()):
        if cid == target:
            continue
        diff = abs(difference['removed_tokens'] - target_removed)
        if diff <= max_diff + 1e-12:
            candidate = (diff, idx, cid)
            if best is None or candidate < best:
                best = candidate
    control = best[2] if best is not None else None
    control_diff = best[0] if best is not None else None
    receipt = next(c for c in source.calls if c['call_id'] == target)
    delivered = next(r['source_seq'] for r in source.requests if r['request_id'] == receipt['delivered_in'])
    plan = dict(
        turn=turn,
        request_id=source.requests[turn - 1]['request_id'],
        target=target,
        delivered_turn=delivered,
        age_turns=turn - delivered,
        control=control,
        candidates=eligible,
    )
    if extended:
        plan['control_token_diff'] = control_diff
        plan['control_match'] = (
            'none' if control is None else 'exact' if control_diff == 0 else 'tolerance'
        )
    return plan


def decision_points(source, task, tokenizer, cfg):
    """Keep the target constant across time. A sweep shares one real source trajectory."""
    if not source.passed:
        return []
    extended = 'control_tolerance' in cfg
    tolerance = cfg.get('control_tolerance', 0)
    last = choose(source, task, tokenizer, cfg['thinking'], tolerance, extended=extended)
    if not last or not cfg.get('sweep'):
        return [last] if last else []
    points = []
    for turn in range(last['delivered_turn'], last['turn']):
        at_turn = dict(task, fork_turn=turn, target_call_id=last['target'])
        point = choose(source, at_turn, tokenizer, cfg['thinking'], tolerance, extended=extended)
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


def comparison(task, source, plan, branches, *, extended=False):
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
    if extended:
        row['target_resource_reaccessed'] = count_resource_reaccess(target, later, drop.calls)
        row['control_match'] = plan.get(
            'control_match',
            'none' if plan['control'] is None else 'exact',
        )
        row['control_token_diff'] = plan.get('control_token_diff')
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
