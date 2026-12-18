"""Paired runs and private, signed data views shared by collection and offline verification."""

from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
import re

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .. import CONFIG, ROOT
from ..checks import require
from ..fetch import sha
from ..inference import render_request, split_thinking
from ..manifest import sign_inventory, verify_signature
from ..production.session import decode_files
from ..storage import canonical, digest, lines, read, write
from .fork import Driver, Run, arms, compare_prefix, comparison, decision_points, valid_tolerance
from .kv import Snapshots, verify_snapshot
from .tasks import inspect_case, run_case

SCHEMA = 'rolo-private-retention/1'


def validate(tasks):
    require(tasks and all(isinstance(t, dict) for t in tasks), 'expected nonempty task list')
    seen = set()
    for task in tasks:
        tid = task.get('task_id')
        require(
            isinstance(tid, str)
            and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', tid)
            and tid.casefold() not in seen,
            'duplicate or unsafe task id',
        )
        seen.add(tid.casefold())
        require(isinstance(task.get('prompt'), str) and task['prompt'].strip(), 'empty question')
        if 'documents' in task:
            docs = task['documents']
            require(
                isinstance(docs, dict)
                and docs
                and all(name and name.isprintable() and isinstance(body, str) for name, body in docs.items()),
                'invalid documents',
            )
            require(isinstance(task.get('answer'), str) and task['answer'].strip(), 'empty exact answer')
            require('inputs' not in task and 'check' not in task, 'ambiguous task format')
            if 'entrypoint' in task:
                require(
                    isinstance(task['entrypoint'], str) and task['entrypoint'] in docs,
                    'unknown entry document',
                )
        else:
            check = task.get('check')
            require(
                isinstance(task.get('inputs'), dict)
                and isinstance(check, dict)
                and check.get('type') in ('exact', 'python', 'workbook', 'browser', 'design'),
                'unknown production task',
            )
            for name, data in task['inputs'].items():
                path = PurePosixPath(name)
                require(path.parts and not path.is_absolute() and '..' not in path.parts, 'unsafe input')
                require(isinstance(data, str), 'expected Base64 input')
            decode_files(task['inputs'])
            if check['type'] == 'exact':
                require(isinstance(check.get('answer'), str), 'missing exact answer')
        if 'fork_turn' in task:
            require(type(task['fork_turn']) is int and task['fork_turn'] >= 2, 'invalid fork turn')
        if 'target_call_id' in task:
            require(isinstance(task['target_call_id'], str) and task['target_call_id'], 'invalid call id')


def demo():
    """A live dependency lookup with a reference taken from this checkout."""
    names = ['requirements.lock', 'requirements-reader.lock']
    docs = {name: (CONFIG / name).read_text() for name in names}
    (answer,) = [row.split('==')[1] for row in docs[names[0]].splitlines() if row.startswith('mlx-lm==')]
    return [
        dict(
            task_id='dependency-version',
            documents=docs,
            answer=answer,
            prompt='Use the read tool to inspect requirements.lock. Which version of mlx-lm is pinned? '
            'Reply only with the version number, with no other text.',
        )
    ]


def settings(
    spec,
    seed,
    thinking,
    max_turns,
    context,
    mode,
    budget,
    image,
    *,
    sweep=False,
    max_tokens=None,
    control_tolerance=0,
):
    limit = (2048 if thinking else 1024) if max_tokens is None else max_tokens
    require(
        2 <= max_turns <= 64 and 0 < limit < context and 0 <= seed < 2**32 - max_turns,
        'invalid generation limits',
    )
    require(valid_tolerance(control_tolerance), 'invalid control tolerance')
    packages = {}
    for name in ('mlx', 'mlx-lm', 'transformers', 'tokenizers'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            # Reader-only installations can still preflight a queue and run simulated tests.
            packages[name] = None
    code = [
        ROOT / 'rolo' / name
        for name in (
            'capture.py',
            'pi.mjs',
            'inference.py',
            'checks.py',
            'sandbox.py',
            'storage.py',
            'manifest.py',
            'grade.py',
            'production/audit.py',
            'production/browser.py',
            'production/workbook.py',
            'production/session.py',
            'production/judge.py',
        )
    ]
    code.extend(sorted(Path(__file__).parent.glob('*.py')))
    return dict(
        schema=SCHEMA,
        teacher=spec,
        engine='mlx',
        thinking=thinking,
        session_seed=seed,
        code={str(p.resolve().relative_to(ROOT)): sha(p) for p in code},
        cache_policy='cold at source and fork, exact prefix within branch',
        intervention='blank one tool message body from the fork onward',
        kv_mode=mode,
        kv_budget_bytes=budget,
        control_tolerance=control_tolerance,
        image=image,
        sweep=sweep,
        packages=packages,
        pi=read(ROOT / 'package.json')['dependencies'],
        pi_lock_sha256=sha(ROOT / 'package-lock.json'),
        limits=dict(
            max_tokens=limit,
            max_turns=max_turns,
            max_tool_calls=max(16, max_turns),
            temperature=0,
            top_k=1,
            top_p=1,
            context_window=context,
            timeout_ms=840000,
        ),
        scope='private evaluation only',
        training_performed=False,
    )


def index(root, run, task, arm, cfg, tokenizer, fork_turn, mask, parent):
    folder = run.store.root
    previous = []
    for n, row in enumerate(run.requests, 1):
        uid = row['request_id']
        gen = run.load(n, 'generation_ref')
        req = run.load(n, 'request_ref')
        require(req['model'] == cfg['teacher']['id'] and req['stream'], 'unexpected model')
        origin = 'prefix_replay' if n < fork_turn else 'native_mlx'
        require(
            gen['origin'] == origin and gen['seed'] == cfg['session_seed'] + n - 1, 'generation provenance'
        )
        rendered = render_request(tokenizer, req, thinking=cfg['thinking'])
        expected = tokenizer.encode(rendered, add_special_tokens=False)
        require(expected == gen['input_ids'], 'rendered input token mismatch')
        output = gen['token_ids']
        if gen['finish_reason'] == 'stop':
            require(output and output[-1] in tokenizer.all_special_ids, 'missing stop token')
            output = output[:-1]
        require(
            tokenizer.decode(output, clean_up_tokenization_spaces=False) == gen['output'],
            'generated text and tokens differ',
        )
        thought, _ = split_thinking(gen['output'])
        require(
            row.get('reasoning_content') == thought
            and row['reasoning'] == ('plaintext' if thought is not None else 'absent'),
            'reasoning field mismatch',
        )
        usage = gen['usage']
        cached = usage['prompt_tokens_details']['cached_tokens']
        require(
            type(cached) is int
            and 0 <= cached < len(expected)
            and cached <= len(previous)
            and previous[:cached] == expected[:cached]
            and (n != fork_turn or cached == 0),
            'unverified cache reuse',
        )
        previous = expected
        info = gen['kv']
        selected = cfg['kv_mode'] == 'all' or (
            cfg['kv_mode'] == 'fork' and arm != 'source' and n == fork_turn
        )
        if origin == 'prefix_replay':
            require(info == {'status': 'replayed'}, 'cache attached to playback')
        elif not selected:
            require(
                info == {'status': 'disabled' if cfg['kv_mode'] == 'off' else 'not_selected'},
                'unexpected cache',
            )
        else:
            require(
                info['status'] in ('stored', 'unsupported_layout', 'budget_exhausted'), 'missing KV status'
            )
            if info['status'] == 'stored':
                verify_snapshot(root, uid, len(expected), info)
        observations = [
            dict(
                call_id=m['tool_call_id'],
                message_index=i,
                masked=bool(mask and n >= mask['from_turn'] and mask['call_id'] == m['tool_call_id']),
                content_sha256=digest(m['content'].encode()),
            )
            for i, m in enumerate(req['messages'])
            if m['role'] == 'tool'
        ]
        yield dict(
            task_id=task['task_id'],
            arm=arm,
            session_id=folder.name,
            request_id=uid,
            turn=n,
            origin=origin,
            parent_request=parent,
            replay_of=gen.get('replay_of'),
            evidence=folder.relative_to(root).as_posix(),
            request_ref=row['request_ref'],
            response_ref=row['response_ref'],
            generation_ref=row['generation_ref'],
            reasoning='incomplete' if row.get('parse_error') == 'unclosed_thinking' else row['reasoning'],
            finish_reason=row['finish_reason'],
            parse_error=row.get('parse_error'),
            prompt_tokens=len(expected),
            completion_tokens=usage['completion_tokens'],
            cached_tokens=cached,
            observations=observations,
            kv=info,
            actions=[
                dict(
                    call_id=c['call_id'],
                    name=c['name'],
                    exit_code=c['exit_code'],
                    result_ref=c['tool_result_ref'],
                    delivered_in=c['delivered_in'],
                )
                for c in run.calls
                if c['request_id'] == uid
            ],
        )


def evaluate(root, tasks, cfg, tokenizer, model=None):
    """Collection supplies a model. Offline mode only reads and checks the captured evidence."""
    validate(tasks)
    require(cfg['schema'] == SCHEMA, 'unexpected protocol')
    snapshots = Snapshots(root, cfg['kv_mode'], cfg['kv_budget_bytes'])
    turns, results = [], []
    for task in tasks:

        def session(arm, source=None, plan=None, mask=None):
            suffix = f".r{plan['turn']}" if plan and cfg.get('sweep') else ''
            name = task['task_id'] + suffix + '.' + arm
            folder = root / 'evidence' / 'runs' / name
            limits = dict(cfg['limits'])
            if mask:
                limits['observation_mask'] = mask
            if model is not None:
                driver = Driver(model, name, snapshots, source, plan['turn'] if plan else None, mask)
                run_case(folder, task, driver, limits, cfg['image'])
            run = Run(
                *inspect_case(
                    folder, task, cfg['teacher']['id'], limits, cfg['image'], regrade=model is not None
                )
            )
            if plan:
                compare_prefix(source, run, plan, mask)
            turns.extend(
                index(
                    root,
                    run,
                    task,
                    arm,
                    cfg,
                    tokenizer,
                    plan['turn'] if plan else 1,
                    mask,
                    plan['request_id'] if plan else None,
                )
            )
            return run

        source = session('source')
        extended = 'control_tolerance' in cfg
        for plan in decision_points(source, task, tokenizer, cfg) or [None]:
            if plan:
                arm_masks = arms(plan)
                if model is not None and cfg['kv_mode'] != 'off':
                    base_tokens = len(source.load(plan['turn'], 'generation_ref')['input_ids'])
                    token_counts = [
                        base_tokens
                        if mask is None
                        else base_tokens - plan['candidates'][mask['call_id']]['removed_tokens']
                        for mask in arm_masks.values()
                    ]
                    estimated = snapshots.estimate_bytes(model, token_counts)
                    snapshots.reserve_group(estimated)
                try:
                    branches = {arm: session(arm, source, plan, mask) for arm, mask in arm_masks.items()}
                finally:
                    snapshots.clear_group()
            else:
                branches = {}
            row = comparison(task, source, plan, branches, extended=extended)
            results.append(row)
            if model is not None:
                print(task['task_id'], plan['request_id'] if plan else '-', row['outcome'], flush=True)

    live = [row for row in turns if row['origin'] == 'native_mlx']
    files = [row['kv'] for row in live if row['kv']['status'] == 'stored']
    total = sum(info['bytes'] for info in files)
    require(total <= cfg['kv_budget_bytes'], 'KV budget exceeded')
    require(
        {p.relative_to(root).as_posix() for p in (root / 'kv').glob('*.safetensors')}
        == {f['file'] for f in files},
        'unlinked KV files',
    )
    summary = dict(
        tasks=len(tasks),
        branches=sum(len(r['branches']) for r in results),
        decisions=sum(r['fork'] is not None for r in results),
        outcomes=dict(Counter(r['outcome'] for r in results)),
        live_requests=len(live),
        truncated_requests=sum(r['finish_reason'] == 'length' for r in live),
        replayed_requests=len(turns) - len(live),
        live_prompt_tokens=sum(r['prompt_tokens'] for r in live),
        live_completion_tokens=sum(r['completion_tokens'] for r in live),
        kv_bytes=total,
        kv_status=dict(Counter(r['kv']['status'] for r in live)),
    )
    return turns, results, summary


def collect(root, tasks, cfg, model):
    validate(tasks)
    require(
        model.name == cfg['teacher']['id'] and model.thinking == cfg['thinking'],
        'model configuration mismatch',
    )
    pub = root.with_name(root.name + '.pub')
    require(not pub.exists() and not pub.is_symlink(), 'public key path occupied')
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    (root / '.gitignore').write_text('*\n')
    write(root / 'settings.json', cfg)
    write(root / 'tasks.json', tasks)
    turns, results, summary = evaluate(root, tasks, cfg, model.tokenizer, model)
    for name, rows in [('turns', turns), ('comparisons', results)]:
        with (root / (name + '.jsonl')).open('xb') as f:
            for row in rows:
                f.write(canonical(row) + b'\n')
    write(root / 'summary.json', summary)
    sign_inventory(
        root, pub, Ed25519PrivateKey.generate(), schema=SCHEMA, batch_id=root.name, scope=cfg['scope']
    )
    return summary


def verify(root, key, tokenizer_dir):
    from transformers import AutoTokenizer

    verify_signature(root, key, schema=SCHEMA)
    cfg = read(root / 'settings.json')
    lock = cfg['teacher']['sha256']
    for name, checksum in lock.items():
        require(Path(name).name == name and name not in ('.', '..'), 'unsafe model file')
        if 'safetensors' not in name:
            require(sha(tokenizer_dir / name) == checksum, 'tokenizer checksum mismatch')
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir.resolve()), local_files_only=True, trust_remote_code=False
    )
    turns, results, summary = evaluate(root, read(root / 'tasks.json'), cfg, tokenizer)
    require(
        turns == lines(root / 'turns.jsonl')
        and results == lines(root / 'comparisons.jsonl')
        and summary == read(root / 'summary.json'),
        'derived views differ',
    )
    return summary
