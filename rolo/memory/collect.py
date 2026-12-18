"""Collect a predeclared cross-session memory trial via local MLX or a remote teacher."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import subprocess
import time
from urllib.parse import urlsplit

from .. import CONFIG, MODELS, ROOT
from ..capture import Capture
from ..checks import require
from ..fetch import sha
from ..inference import LocalModel, RemoteModel
from ..storage import Evidence, append, ms, read, write
from .audit import validate_trial
from .pilot import LIMITS, SEED, plan
from .protocol import Ledger, conversation


def _pkg_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def session(store, model, uid, event, arm, records, *, limits=LIMITS):
    path = store.root / 'evidence/runs' / uid
    path.mkdir(parents=True)
    started = time.monotonic()
    system, tools, prompt = conversation(event)
    ledger = Ledger(store, event, arm, records)
    capture = Capture(
        store, path, ledger, model, '', system=system, tools=tools, limits=limits, tool_source='memory'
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


def collect(
    root,
    *,
    plan_path=None,
    answer_key_path=None,
    remote_url=None,
    remote_model=None,
    protocol=None,
    provider=None,
    expected_model=None,
    remote_key_env='ROLO_REMOTE_API_KEY',
    max_tokens=None,
):
    require((plan_path is None) == (answer_key_path is None), '--plan and --answer-key must be supplied together')
    require((remote_url is None) == (remote_model is None), '--remote-url and --remote-model must be supplied together')
    external_plan = plan_path is not None
    trial, key = (read(plan_path), read(answer_key_path)) if external_plan else plan()
    validate_trial(trial, key)

    is_remote = remote_url is not None
    base_limits = dict(trial.get('limits', LIMITS))
    if is_remote:
        url = urlsplit(remote_url)
        resolved_protocol = protocol or (
            'responses'
            if url.hostname == 'api.openai.com' or url.path.rstrip('/').endswith('/responses')
            else 'chat-completions-sse'
        )
        api_key = os.getenv(remote_key_env)
        require(
            api_key or url.hostname in ('127.0.0.1', 'localhost', '::1'),
            'missing API key in ' + remote_key_env,
        )
        # Validate URL and protocol before creating output directory.
        RemoteModel(remote_model, remote_url, api_key, expected_model=expected_model, protocol=resolved_protocol)
        session_limits = dict(
            max_tokens=max_tokens or (base_limits['max_tokens'] if external_plan else max(1024, base_limits['max_tokens'])),
            max_turns=base_limits['max_turns'],
            timeout_ms=base_limits['timeout_ms'],
        )
        spec = dict(
            id=remote_model,
            provider=provider or 'remote',
            expected_model=expected_model,
            protocol=resolved_protocol,
            sha256={},
        )
    else:
        session_limits = base_limits
        if max_tokens is not None:
            session_limits = dict(session_limits, max_tokens=max_tokens)
        spec = read(CONFIG / 'models.lock.json')['teacher']

    root.mkdir(parents=True, exist_ok=False)
    store = Evidence(root)
    write(root / 'plan.json', trial)
    write(root / 'answer_key.json', key)
    files = [
        ROOT / 'rolo' / name
        for name in (
            '__init__.py',
            'capture.py',
            'pi.mjs',
            'inference.py',
            'responses.py',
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
    env_record = dict(
        teacher=spec,
        provider=(provider or 'remote') if is_remote else 'local MLX',
        thinking=False,
        skill=False,
        pi=read(ROOT / 'package.json')['dependencies'],
        node=subprocess.check_output(['node', '-v'], text=True).strip(),
        python=platform.python_version(),
        platform=platform.platform(),
        packages={name: _pkg_version(name) for name in ('mlx', 'mlx-lm', 'transformers', 'tokenizers')},
        code={str(p.relative_to(ROOT)): store.put(p.read_bytes()) for p in files},
        plan_sha256=sha(root / 'plan.json'),
        answer_key_sha256=sha(root / 'answer_key.json'),
        started_ns=time.time_ns(),
        purpose='private evaluation, synthetic business data',
        training_performed=False,
    )
    if external_plan or is_remote or max_tokens is not None:
        env_record.update(external_plan=external_plan, remote=is_remote, limits=session_limits)
    write(root / 'environment.json', env_record)

    local_model = None if is_remote else LocalModel(spec, MODELS / 'teacher', session_seed=trial.get('seed', SEED))
    events = {e['id']: e for e in trial['events']}
    records = []
    for i, job in enumerate(trial['jobs'], 1):
        print(f'{i}/{len(trial["jobs"])} {job["id"]}', flush=True)
        active_model = (
            RemoteModel(remote_model, remote_url, api_key, expected_model=expected_model, protocol=resolved_protocol)
            if is_remote
            else local_model
        )
        trace = session(
            store, active_model, job['id'], events[job['event']], job['arm'], records, limits=session_limits
        )
        print(' ', trace['written'] or trace['submission'] or 'no change', flush=True)
    write(root / 'collected.json', dict(sessions=len(trial['jobs']), finished_ns=time.time_ns()))


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='fresh private batch directory')
    parser.add_argument('--plan', type=Path, help='external predeclared memory plan JSON')
    parser.add_argument('--answer-key', type=Path, help='external independent answer key JSON')
    parser.add_argument('--remote-url', default=None, help='remote OpenAI-compatible or Responses endpoint URL')
    parser.add_argument('--remote-model', default=None, help='remote teacher model identifier')
    parser.add_argument(
        '--protocol',
        choices=('responses', 'chat-completions-sse'),
        default=None,
        help='remote wire protocol (defaults to responses at api.openai.com, chat-completions-sse elsewhere)',
    )
    parser.add_argument('--provider', default=None, help='remote provider label')
    parser.add_argument('--expected-model', default=None, help='pin expected reported_model from remote teacher')
    parser.add_argument('--remote-key-env', default='ROLO_REMOTE_API_KEY', help='environment variable for API key')
    parser.add_argument('--max-tokens', type=int, default=None, help='override per-turn max_tokens')
    args = parser.parse_args(argv)
    if (args.plan is None) != (args.answer_key is None):
        parser.error('supply --plan and --answer-key together')
    if (args.remote_url is None) != (args.remote_model is None):
        parser.error('supply --remote-url and --remote-model together')
    collect(
        args.out,
        plan_path=args.plan,
        answer_key_path=args.answer_key,
        remote_url=args.remote_url,
        remote_model=args.remote_model,
        protocol=args.protocol,
        provider=args.provider,
        expected_model=args.expected_model,
        remote_key_env=args.remote_key_env,
        max_tokens=args.max_tokens,
    )


if __name__ == '__main__':
    main()
