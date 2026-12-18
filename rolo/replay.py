"""Re-execute unchanged general-tool actions with no model and no Skill files."""

import re
import time
from .checks import require
from .sandbox import Box, grade_many
from .storage import ms, read


def normalized(text):
    # Only replace ls -l timestamps. Never change amounts, formulas, or paths.
    return re.sub(
        r'(?m)^([d\-][rwxstST-]{9}\s+\d+\s+\S+\s+\S+\s+\d+)\s+'
        r'[A-Z][a-z]{2}\s+\d{1,2}\s+(?:\d\d:\d\d|\d{4})\s',
        r'\1 <mtime> ',
        text,
    )


def replay(store, image, task, trace, calls, messages):
    start = time.monotonic()
    frozen = store.get(task['input_ref'])
    steps = []
    result = dict(
        replay_status='rejected',
        steps=steps,
        normalization='p0-v1',
        transform_kind='remove_system_suffix',
        transform_version='1',
        trace_id=trace['trace_id'],
    )
    expected = {m['tool_call_id']: m['content'] for m in messages if m['role'] == 'tool'}
    require(calls and list(expected) == [x['call_id'] for x in calls], 'incomplete replay plan')
    profile_path = store.root / 'profile.json'
    mode = read(profile_path)['limits'].get('truncation_mode', 'tail') if profile_path.exists() else 'tail'
    with Box(image, frozen, store, truncation_mode=mode) as box:
        result['initial'] = box.initial
        if box.initial != read(store.root / 'evidence/runs' / trace['trace_id'] / 'initial.json'):
            result.update(reason='initial state changed', elapsed_ms=ms(start))
            return result
        for original in calls:
            cid = original['call_id']
            actual, text = box.call(cid, original['name'], original['args'])
            same = (
                normalized(text) == normalized(expected[cid]) and original['exit_code'] == actual['exit_code']
            )
            steps.append(dict(**actual, matched=same, exact=text == expected[cid]))
            if not same:
                result.update(reason='feedback changed at ' + cid, elapsed_ms=ms(start))
                return result
        output = box.output(box.snapshot())
    grade = grade_many(image, task, frozen, [output])[0]
    result.update(output_ref=store.put(output), verification=grade, elapsed_ms=ms(start))
    if grade['verdict'] == 'pass':
        result['replay_status'] = 'passed'
    else:
        result['reason'] = 'independent grade ' + grade['verdict']
    return result
