"""Check action labels against the real student tokenizer. Never load student weights."""

import ast
import json
import re
from .checks import require
from .tasks import DIRECT_COMMAND


def method_issue(task, calls):
    """Check the requested method separately from the spreadsheet verdict. Never execute code."""
    if DIRECT_COMMAND not in task['prompt']:
        return None
    if len(calls) != 1 or calls[0]['name'] != 'bash':
        return 'expected one bash call'
    command = calls[0]['args']['command'].strip()
    script = re.fullmatch(r"""python3\s+-\s*<<\s*(['"]?)(\w+)\1\n(.+)\n\2""", command, re.S)
    if not script:
        return 'cannot verify direct assignments'
    try:
        code = ast.parse(script[3])
    except (SyntaxError, ValueError, RecursionError):
        return 'cannot parse workbook script'
    if any(isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.comprehension)) for node in ast.walk(code)):
        return 'loop violates the requested method'
    if not any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, (ast.Subscript, ast.Attribute)) for target in node.targets)
        for node in ast.walk(code)
    ):
        return 'cannot verify direct assignments'
    return None


def superseded_outputs(store, calls):
    """A later replacement leaves the earlier workbook outside the final grade."""

    def output(ref):
        return json.loads(store.get(ref)).get('work/fixed.xlsx', {}).get('ref')

    if not calls:
        return set()
    final = output(calls[-1]['after'])
    return {
        c['call_id']
        for c in calls
        if (saved := output(c['after'])) and saved != final and saved != output(c['before'])
    }


def targets(messages, calls, reply_status, *, superseded=()):
    selected, excluded, actions, indices, seen = [], [], [], [], set()
    by_id = {r['call_id']: r for r in calls}
    for i, msg in enumerate(messages):
        if msg['role'] != 'assistant':
            continue
        for call in msg.get('tool_calls', []):
            cid = call['id']
            if cid not in by_id:
                actions.append(dict(call_id=cid, kind='error', message_index=i))
                excluded.append(dict(call_id=cid, reason='rejected_by_pi'))
                continue
            r = by_id[cid]
            key = (
                r['before']['sha256'],
                r['name'],
                json.dumps(r['args'], sort_keys=True),
                r['tool_result_ref']['sha256'],
            )
            if r['exit_code'] != 0:
                kind = 'error'
            elif r['before'] == r['after'] and key in seen:
                kind = 'redundant'
            elif cid in superseded or r['truncated'] or not r['delivered_in']:
                kind = 'unknown'
            else:
                kind = 'valid'
            seen.add(key)
            actions.append(dict(call_id=cid, kind=kind, message_index=i))
            if kind == 'valid':
                selected.append(cid)
                if i not in indices:
                    indices.append(i)
            else:
                reason = 'superseded_output' if cid in superseded and kind == 'unknown' else kind
                excluded.append(dict(call_id=cid, reason=reason))
    terminal = (
        reply_status == 'confirmed'
        and messages[-1]['role'] == 'assistant'
        and not messages[-1].get('tool_calls')
    )
    if terminal:
        indices.append(len(messages) - 1)
    return dict(
        target_message_indices=indices,
        target_call_ids=selected,
        excluded_calls=excluded,
        terminal_supervised=terminal,
    ), actions


def render(tokenizer, messages, tools, labels):
    def template(history, prompt=False):
        return tokenizer.apply_chat_template(
            history, tokenize=False, tools=tools, add_generation_prompt=prompt, enable_thinking=False
        )

    text = template(messages)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']
    require(len(ids) <= 8192, 'critical target would be truncated')
    intervals = []

    def include(i, a, b, cid=None):
        indices = [j for j, (start, end) in enumerate(enc['offset_mapping']) if start < b and end > a]
        require(
            indices
            and tokenizer.decode(ids[indices[0] : indices[-1] + 1], clean_up_tokenization_spaces=False)
            == text[a:b],
            f'nonseparable label {i}/{cid}',
        )
        intervals.append(dict(start=indices[0], end=indices[-1] + 1, message_index=i, call_id=cid))

    selected = labels['target_call_ids']
    require(len(selected) == len(set(selected)), 'duplicate target call')
    for i in labels['target_message_indices']:
        m = messages[i]
        require(m['role'] == 'assistant', 'non-assistant label')
        prefix = template(messages[:i], True)
        require(text.startswith(prefix), 'rendered prefix drift')
        start = len(prefix)
        end = text.index('<|im_end|>', start)
        after = end + len('<|im_end|>')
        calls = m.get('tool_calls', [])
        if not calls:
            require(i == len(messages) - 1 and labels['terminal_supervised'], 'unexpected text target')
            # Some Qwen templates synthesize an empty think block only on the final turn.
            start = end - len(m['content'])
            require(
                text[len(prefix) : start] in ('', '<think>\n\n</think>\n\n')
                and text[start:end] == m['content'],
                'terminal mismatch',
            )
            include(i, start, after)
            continue
        parts = list(re.finditer(r'<tool_call>\n(.*?)\n</tool_call>', text[start:end], re.S))
        require(len(parts) == len(calls), 'render lost a call')
        for c, match in zip(calls, parts):
            require(json.loads(match[1]) == c['function'], 'name or arguments changed')
            if c['id'] not in selected:
                continue
            left = start + match.start()
            right = start + match.end()
            if len(calls) == 1 and left == start and right == end:
                right = after
            include(i, left, right, c['id'])
    require([s['call_id'] for s in intervals if s['call_id']] == selected, 'target mismatch')
    require(
        intervals and all(a['end'] <= b['start'] for a, b in zip(intervals, intervals[1:])),
        'empty or overlapping supervision',
    )
    return dict(
        input_ids=ids, intervals=intervals, supervised_tokens=sum(x['end'] - x['start'] for x in intervals)
    )
