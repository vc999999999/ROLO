"""Collect a predeclared cross-session memory trial locally via Pi and MLX."""

import argparse
import os
from pathlib import Path
import platform
import subprocess
import time
from importlib.metadata import version

from .. import CONFIG, MODELS, ROOT
from ..capture import Capture
from ..fetch import sha
from ..inference import LocalModel
from ..storage import Evidence, append, ms, read, write
from .pilot import LIMITS, SEED, plan
from .protocol import Ledger, conversation


def session(store, model, uid, event, arm, records):
    path = store.root / 'evidence/runs' / uid
    path.mkdir(parents=True)
    started = time.monotonic()
    system, tools, prompt = conversation(event)
    ledger = Ledger(store, event, arm, records)
    capture = Capture(
        store, path, ledger, model, '', system=system, tools=tools, limits=LIMITS, tool_source='memory'
    )
    requests, calls = capture.run(dict(prompt=prompt))
    write(path / 'final.json', ledger.snapshot())
    trace = dict(
        id=uid,
        event=event['id'],
        arm=arm,
        requests=len(requests),
        calls=len(calls),
        written=ledger.written,
        submission=ledger.submission,
        elapsed_ms=ms(started),
    )
    append(store.root / 'sessions.jsonl', trace)
    if ledger.written:
        records.append(ledger.written)
    return trace


def collect(root):
    root.mkdir(parents=True, exist_ok=False)
    store = Evidence(root)
    trial, key = plan()
    write(root / 'plan.json', trial)
    write(root / 'answer_key.json', key)
    spec = read(CONFIG / 'models.lock.json')['teacher']
    files = [
        ROOT / 'rolo' / name
        for name in (
            '__init__.py',
            'capture.py',
            'pi.mjs',
            'inference.py',
            'storage.py',
            'sandbox.py',
            'fetch.py',
        )
    ]
    files += [
        Path(__file__).parent / name for name in ('__init__.py', 'pilot.py', 'protocol.py', 'collect.py')
    ]
    files += [
        ROOT / 'package-lock.json',
        CONFIG / 'models.lock.json',
        CONFIG / 'requirements.lock',
        CONFIG / 'requirements-reader.lock',
    ]
    write(
        root / 'environment.json',
        dict(
            teacher=spec,
            provider='local MLX',
            thinking=False,
            skill=False,
            pi=read(ROOT / 'package.json')['dependencies'],
            node=subprocess.check_output(['node', '-v'], text=True).strip(),
            python=platform.python_version(),
            platform=platform.platform(),
            packages={name: version(name) for name in ('mlx', 'mlx-lm', 'transformers', 'tokenizers')},
            code={str(p.relative_to(ROOT)): store.put(p.read_bytes()) for p in files},
            plan_sha256=sha(root / 'plan.json'),
            answer_key_sha256=sha(root / 'answer_key.json'),
            started_ns=time.time_ns(),
            purpose='private evaluation, synthetic business data',
            training_performed=False,
        ),
    )
    model = LocalModel(spec, MODELS / 'teacher', session_seed=SEED)
    events = {e['id']: e for e in trial['events']}
    records = []
    for i, job in enumerate(trial['jobs'], 1):
        print(f'{i}/{len(trial["jobs"])} {job["id"]}', flush=True)
        trace = session(store, model, job['id'], events[job['event']], job['arm'], records)
        print(' ', trace['written'] or trace['submission'] or 'no change', flush=True)
    write(root / 'collected.json', dict(sessions=len(trial['jobs']), finished_ns=time.time_ns()))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='fresh private batch directory')
    collect(parser.parse_args().out)
