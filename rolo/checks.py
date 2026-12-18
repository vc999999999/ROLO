"""Reconcile Pi events, physical requests and tool receipts, then check task-specific state."""

import json
from pathlib import PurePosixPath
import re
from .capture import decode_response, SYSTEM, skill_prompt
from .inference import parse_generation
from .sandbox import TOOLS, format_tool_output
from .storage import digest, lines, read


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked_tree(store, ref):
    tree = json.loads(store.get(ref))
    for name, entry in tree.items():
        path = PurePosixPath(name)
        require(
            path.parts
            and path.parts[0] in ('work', 'home', 'tmp')
            and '..' not in path.parts
            and path.as_posix() == name
            and '\\' not in name,
            'unsafe state path',
        )
        if 'ref' in entry:
            store.get(entry['ref'])
    return tree


def snapshot_gaps(store, folder):
    steps = lines(folder / 'tools.jsonl') if (folder / 'tools.jsonl').exists() else []
    refs = [read(folder / 'initial.json'), *(s['after'] for s in steps)]
    return [
        dict(step=i, path=path, reason=entry['kind'])
        for i, ref in enumerate(refs)
        for path, entry in checked_tree(store, ref).items()
        if not entry.get('recoverable', True)
    ]


def check_generation(gen, r):
    content, calls, reason, error = parse_generation(
        gen['output'], r['source_seq'], gen['finish_reason'], adapter=gen.get('adapter')
    )
    for call in calls:
        call.pop('index')
    require(
        content == r['message']['content']
        and calls == r['message'].get('tool_calls', [])
        and reason == r['finish_reason'],
        'generation and response differ',
    )
    if 'parse_error' in r:
        require(error == r['parse_error'], 'parse error status')
    return error


def message_values(messages):
    """Pi re-serializes JSON function arguments. Compare values without changing wire evidence."""
    for message in messages:
        if 'tool_calls' not in message:
            yield message
            continue
        calls = []
        for call in message['tool_calls']:
            fn = call['function']
            arguments = json.dumps(json.loads(fn['arguments']), sort_keys=True, allow_nan=False)
            calls.append(dict(call, function=dict(fn, arguments=arguments)))
        yield dict(message, tool_calls=calls)


def model_view(history, turn, mask):
    """Independently reproduce the one permitted change to a branch's wire history."""
    if not mask or turn < mask['from_turn']:
        return history
    positions = [i for i, m in enumerate(history)
                 if m['role'] == 'tool' and m['tool_call_id'] == mask['call_id']]
    require(len(positions) == 1, 'missing or ambiguous observation')
    result = list(history)
    i = positions[0]
    result[i] = dict(result[i], content='')
    return result


def check_session(store, uid, system, prompt, definitions, limits, *, tool_source, with_skill=False,
                  directory=None, final_snapshot=None, observation_mask=None):
    path = directory if directory is not None else store.root / 'evidence/runs' / uid
    reqs = lines(path / 'requests.jsonl')
    tools = lines(path / 'tools.jsonl') if (path / 'tools.jsonl').exists() else []
    events = lines(path / 'events.jsonl')
    counts = read(path / 'source.json')
    for rows, source in ((events, 'pi'), (reqs, 'proxy'), (tools, tool_source)):
        require(len(rows) == counts[source], source + ' count')
        for n, row in enumerate(rows, 1):
            require(row['source_seq'] == n and row['source_id'] == source, source + ' sequence gap')
            if source == 'pi':
                require(row['capture_seq'] == n, 'capture gap')
    if 'pi_stream_sha256' in counts:
        journal = path / 'pi-stream.jsonl'
        require(digest(journal.read_bytes()) == counts['pi_stream_sha256'], 'native event hash')
        raw = lines(journal)
        require(
            raw.pop() == dict(end=True, emitted=len(events))
            and events == [dict(capture_seq=i, **item) for i, item in enumerate(raw, 1)],
            'native event mismatch',
        )
    require(
        reqs
        and events
        and events[0]['event']['type'] == 'agent_start'
        and events[-1]['event']['type'] == 'agent_end',
        'Pi lifecycle incomplete',
    )
    native = [e['event']['message'] for e in events if e['event']['type'] == 'message_end']
    answers = [m for m in native if m['role'] == 'assistant']
    require(len(answers) == len(reqs), 'Pi response count')
    dispatch = lines(path / 'dispatch.jsonl')
    require(len(dispatch) == len(reqs), 'physical request count')
    history = [dict(role='system', content=system), dict(role='user', content=prompt)]
    require(
        [dict(role=m['role'], content=m['content']) for m in native[:2]] == history, 'native prompt mismatch'
    )
    declarations = [dict(type='function', function=t) for t in definitions]
    require(
        len({r['attempt_id'] for r in reqs}) == len({r['request_id'] for r in reqs}) == len(reqs),
        'duplicate physical request ID',
    )
    calls = {}
    tree = read(path / 'initial.json')
    for row in tools:
        require(row['call_id'] not in calls, 'duplicate call')
        calls[row['call_id']] = row
    pi_results = [m for m in native if m['role'] == 'toolResult']
    results = {m['toolCallId']: m for m in pi_results}
    require(len(results) == len(pi_results), 'duplicate Pi result')
    require([k for k in results if k in calls] == list(calls), 'Pi result order')
    for tool in tools:
        result = results[tool['call_id']]
        require(
            result['toolName'] == tool['name']
            and result['details']['exitCode'] == tool['exit_code']
            and result['content'] == [dict(type='text', text=store.get(tool['tool_result_ref']).decode())],
            'native tool result mismatch',
        )
    if tools:
        for execution, tool in zip(lines(path / 'executions.jsonl'), tools, strict=True):
            require(all(tool.get(k) == v for k, v in execution.items()), 'tool event drift')
    seen = []
    for i, r in enumerate(reqs):
        require(
            r['status_code'] == 200
            and r['request_id'] == f'{uid}-r{i + 1}'
            and r['attempt_id'] == r['request_id'] + '-a1',
            'foreign or failed request',
        )
        require(all(r.get(k) == v for k, v in dispatch[i].items()), 'request identity mismatch')
        req = json.loads(store.get(r['request_ref']))
        require(
            all(
                req[limits.get('max_tokens_field', k) if k == 'max_tokens' else k] == v
                for k, v in limits.items()
                if k in ('temperature', 'max_tokens', 'top_p', 'top_k')
            ),
            'sampling drift',
        )
        available = declarations
        if limits.get('routing_tools'):
            routed = set(limits['routing_tools'])
            available = [t for t in declarations if (t['function']['name'] in routed) == (i == 0)]
            require(available, 'empty tools for phase')
        if limits.get('router_only_first') and i == 0:
            available = [t for t in declarations if t['function']['name'] == 'load_skill']
            require(len(available) == 1, 'invalid routing tools')
        visible_history = model_view(history, i + 1, observation_mask)
        require(
            list(message_values(req['messages'])) == list(message_values(visible_history)) and req['tools'] == available,
            'physical prefix or tools changed',
        )
        require(r['skill_in_request'] == with_skill, 'skill exposure mismatch')
        msg, reason, usage = decode_response(store.get(r['response_ref']))
        require((msg, reason, usage) == (r['message'], r['finish_reason'], r['usage']), 'response drift')
        gen = json.loads(store.get(r['generation_ref']))
        if not gen.get('remote'):
            if req['model'] != 'fixture':
                check_generation(gen, r)
            require(
                gen['usage'] == usage
                and len(gen['token_ids']) == len(gen['logprobs']) == usage['completion_tokens']
                and len(gen['input_ids']) == usage['prompt_tokens'],
                'token counts',
            )
        pi = answers[i]
        native_calls = [c for c in pi['content'] if c['type'] == 'toolCall']
        require(
            ''.join(c['text'] for c in pi['content'] if c['type'] == 'text') == msg['content'],
            'Pi assistant text',
        )
        require(len(native_calls) == len(msg.get('tool_calls', [])), 'Pi tool count')
        # pi-ai serializes an empty assistant tool-call preamble as null on the wire.
        history.append({**msg, 'content': msg['content'] or None})
        for c, n in zip(msg.get('tool_calls', []), native_calls):
            cid = c['id']
            seen.append(cid)
            fn = c['function']
            require(
                cid in results
                and n['id'] == cid
                and fn['name'] == n['name']
                and json.loads(fn['arguments']) == n['arguments'],
                'native tool pairing',
            )
            if cid not in calls:
                # Pi may reject a tool name or arguments before invoking the sandbox.
                result = results[cid]
                require(
                    result['isError']
                    and result['toolName'] == fn['name']
                    and not result['details']
                    and len(result['content']) == 1
                    and result['content'][0]['type'] == 'text',
                    'missing execution',
                )
                history.append(dict(role='tool', content=result['content'][0]['text'], tool_call_id=cid))
                continue
            row = calls[cid]
            require(
                row['request_id'] == r['request_id']
                and row['attempt_id'] == r['attempt_id']
                and n['name'] == row['name']
                and n['arguments'] == row['args'],
                'tool pairing',
            )
            require(row['before'] == tree, 'writable state changed outside recorded step')
            tree = row['after']
            expected = store.get(row['tool_result_ref']).decode()
            if i + 1 < len(reqs):
                visible = expected
                if (observation_mask and cid == observation_mask['call_id']
                        and i + 2 >= observation_mask['from_turn']):
                    visible = ''
                require(
                    row['delivered_in'] == reqs[i + 1]['request_id']
                    and store.get(row['model_visible_output_ref']).decode() == visible,
                    'feedback mismatch',
                )
            else:
                require(
                    row['delivered_in'] is None and row['model_visible_output_ref'] is None,
                    'post-terminal feedback',
                )
            history.append(dict(role='tool', content=expected, tool_call_id=cid))
    require(seen == list(results), 'missing or reordered actions')
    require(tree == (read(path / 'final.json') if final_snapshot is None else final_snapshot),
            'final snapshot mismatch')
    return history, declarations, reqs, tools


def reconcile(store, trace, task, skill):
    path = store.root / 'evidence/runs' / trace['trace_id']
    profile = read(store.root / 'profile.json')
    with_skill = trace['arm'] == 'with'
    require(trace['usage'] == ('injected' if with_skill else 'none'), 'usage mismatch')
    system = skill_prompt(skill, profile['system']) if with_skill else profile['system']
    history, declarations, reqs, tools = check_session(
        store, trace['trace_id'], system, task['prompt'], profile['tools'], profile['limits'],
        tool_source='sandbox', with_skill=with_skill,
    )
    require(len(reqs) == trace['requests'] and len(tools) == trace['tools'], 'summary count')
    tree = read(path / 'initial.json')
    require(
        checked_tree(store, tree)['work/input.xlsx']['ref']['sha256']
        == task['input_ref']['sha256']
        == task['input_sha256'],
        'unfrozen input',
    )
    store.get(task['input_ref'])
    truncation_mode = profile['limits'].get('truncation_mode', 'tail')
    for row in tools:
        tree = row['after']
        require(
            checked_tree(store, tree)['work/input.xlsx']['ref']['sha256'] == task['input_sha256'],
            'input changed during execution',
        )
        raw = json.loads(store.get(row['raw_output_ref']))
        full = (store.get(raw['stdout']) + store.get(raw['stderr'])).decode(errors='replace')
        expected, expected_clipped = format_tool_output(full, row['exit_code'], truncation_mode)
        require(
            row['truncated'] == expected_clipped
            and store.get(row['tool_result_ref']).decode() == expected,
            'truncation mismatch',
        )
    artifact = json.loads(store.get(tree)).get('work/fixed.xlsx', {}).get('ref')
    require((store.get(artifact) if artifact else b'') == store.get(trace['output_ref']), 'artifact mismatch')
    require(trace['verdict'] == read(path / 'verification.json')['verdict'], 'verdict mismatch')
    require(
        trace['input_tokens'] == sum((r.get('usage') or {}).get('prompt_tokens', 0) for r in reqs)
        and trace['output_tokens'] == sum((r.get('usage') or {}).get('completion_tokens', 0) for r in reqs),
        'token usage mismatch',
    )
    last = reqs[-1]
    if 'stop_reason' in trace:
        require(
            trace['stop_reason'] == (last.get('parse_error') or last['finish_reason']), 'stop reason mismatch'
        )
    require(
        (trace['execution'] == 'completed')
        == (last['finish_reason'] == 'stop' and not last.get('parse_error')),
        'completion status',
    )
    reply = read(path / 'reply_audit.json')
    confirmed = (
        trace['execution'] == 'completed'
        and trace['output_ref']['bytes'] > 0
        and last['message']['content'].strip() == 'fixed.xlsx'
    )
    require(
        reply['text'] == last['message']['content'].strip()
        and reply['status'] == ('confirmed' if confirmed else 'review'),
        'reply audit mismatch',
    )
    return history, declarations, reqs, tools


def detached(history, declarations, skill, system=SYSTEM):
    require(history[0]['content'] == skill_prompt(skill, system), 'no verified injection')
    rebuilt = [dict(type='function', function=t) for t in TOOLS]
    require(rebuilt == declarations, 'deployment protocol changed')
    messages = [dict(role='system', content=system), *history[1:]]
    messages = json.loads(json.dumps(messages))
    for message in messages:
        for c in message.get('tool_calls', []):
            require(c['function']['name'] in [t['name'] for t in TOOLS], 'unknown tool')
            c['function']['arguments'] = json.loads(c['function']['arguments'])
        if message.get('content') is None:
            message.pop('content', None)
    text = json.dumps(messages, ensure_ascii=False).lower()
    require(
        not re.search(
            r'\bskill(s)?\b|ledger-audit|the (?:above )?guide|指南|/users/|\.pem\b|'
            r'authorization:|api[_-]?key|<\|im_(?:start|end)\|>|<think>',
            text,
        ),
        'residual dependency',
    )
    words = skill.lower().split()
    for i in range(len(words) - 8):
        require(' '.join(words[i : i + 9]) not in text, 'verbatim skill passage')
    return messages, rebuilt
