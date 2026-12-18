"""The P0 collector. Model inference only, no weight updates or remote calls."""

import argparse
import os
from pathlib import Path
import platform
import subprocess
import time
from uuid import uuid4

from . import CONFIG, MODELS, ROOT
from .capture import Capture, LIMITS, SYSTEM
from .inference import LocalModel, RemoteModel
from .sandbox import Box, grade_many, image_id, docker, POLICY, TOOLS
from .storage import Evidence, append, digest, lines, ms, read, write
from .tasks import CASES, ledger, references

SKILL = ROOT / 'skills/ledger-audit/SKILL.md'


def gate(image, task, data):
    start = time.monotonic()
    controls = list(references(task, data))
    grades = grade_many(image, task, data, [d for _, d, _ in controls])
    rows = [
        dict(case=name, sha256=digest(book), expected=expected, result=g)
        for (name, book, expected), g in zip(controls, grades, strict=True)
    ]
    return dict(
        task_id=task['task_id'],
        cases=rows,
        elapsed_ms=ms(start),
        passed=len(rows) == 10 and all(x['result']['verdict'] == x['expected'] for x in rows),
    )


def freeze(store, image, *, fixture=False, remote_url=None, remote_model=None, repetitions=1, allow_loops=False, thinking=False):
    env = docker(
        'run',
        '--rm',
        *POLICY,
        image,
        'sh',
        '-c',
        'python3 --version; python3 -c "import openpyxl;print(openpyxl.__version__)"; soffice --version',
    )
    lock = read(CONFIG / 'models.lock.json')
    skill = SKILL.read_text()
    limits = {**LIMITS, 'max_tokens': 2048} if thinking else LIMITS
    profile = dict(
        protocol='pi-openai-completions-v1',
        implementation='pi-agent-core@1.6.1',
        system=SYSTEM,
        tools=TOOLS,
        skill_protocol='system_suffix_injection',
        teacher_thinking=thinking,
        max_output_chars=6000,
        observations='steps only; within-command transients unobserved',
        replay_normalization='p0-v1: ls -l timestamps only',
        limits=limits,
    )
    write(store.root / 'profile.json', profile)
    rights = dict(training=None, redistribution=None, commercial=None, evaluation=True)
    if remote_url:
        teacher_spec = dict(
            id=remote_model,
            provider='remote_openai',
            endpoint=remote_url,
            sha256={},
            allowed_uses=dict(training=True, redistribution=True, commercial=True, evaluation=True),
            terms='verify model license before public release',
            model_card_ref=None,
        )
    else:
        teacher_spec = dict(
            **lock['teacher'],
            provider='local MLX',
            allowed_uses=dict(training=True, redistribution=True, commercial=True, evaluation=True),
            terms='https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE',
            model_card_ref=store.put((MODELS / 'teacher/README.md').read_text()),
        )
    write(
        store.root / 'sources.json',
        dict(
            teacher=teacher_spec,
            skill=dict(
                skill_id='ledger-audit',
                skill_type='knowledge_sop',
                source='project-authored',
                revision=digest(skill.encode()),
                content_ref=store.put(skill),
                terms='original, private P0 evaluation',
                allowed_uses=rights,
            ),
            task=dict(
                terms='original, private P0 evaluation',
                source='synthetic ledger generator',
                allowed_uses=rights,
            ),
            artifacts=dict(terms='internal audit pending content review', allowed_uses=rights),
            tokenizer=lock['student'],
        ),
    )
    files = [
        ROOT / 'package-lock.json',
        CONFIG / 'models.lock.json',
        CONFIG / 'requirements.lock',
        CONFIG / 'requirements-reader.lock',
        ROOT / 'sandbox/Dockerfile',
        ROOT / 'rolo/pi.mjs',
        *sorted((ROOT / 'rolo').glob('*.py')),
    ]
    write(
        store.root / 'environment.json',
        dict(
            image=image,
            policy=POLICY,
            os=platform.platform(),
            node=subprocess.check_output(['node', '--version'], text=True).strip(),
            machine=platform.machine(),
            hardware=subprocess.check_output(
                ['sysctl', '-n', 'machdep.cpu.brand_string', 'hw.memsize'], text=True
            )
            .strip()
            .splitlines()
            if platform.system() == 'Darwin'
            else None,
            python=platform.python_version(),
            sandbox_versions=env.decode().splitlines(),
            code={str(p.relative_to(ROOT)): store.put(p.read_bytes()) for p in files},
        ),
    )
    tasks, jobs = {}, []
    for i in range(len(CASES)):
        task, data = ledger(i, direct_only=not allow_loops)
        task['input_ref'] = store.put(data, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        tasks[task['task_id']] = task
        append(store.root / 'tasks.jsonl', task)
        for rep in range(1, repetitions + 1):
            for arm in ['with', 'without'] if i % 2 == 0 else ['without', 'with']:
                jobs.append(
                    dict(job_id=f'job-{len(jobs) + 1:02}', arm=arm, task_id=task['task_id'], rep=rep)
                    if repetitions > 1
                    else dict(job_id=f'job-{len(jobs) + 1:02}', arm=arm, task_id=task['task_id'])
                )
    write(
        store.root / 'plan.json',
        dict(
            batch_id=store.root.name,
            jobs=jobs,
            created_ns=time.time_ns(),
            repetitions=repetitions,
            fixture=fixture,
            primary='paired Tier 1 pass rate by assigned arm',
            pilot_rule='all 5 pairs graded and at least 1 extra pass with skill; exploratory only',
            missing='ungraded blocks lift; retain all attempts',
            budget=f'{len(jobs)} {"remote" if remote_url else "local"} attempts',
            seed=1729,
        ),
    )
    return tasks, jobs, skill, teacher_spec


def attempt(store, image, task, job, model, skill):
    trace_id = uuid4().hex
    folder = store.root / 'evidence' / 'runs' / trace_id
    folder.mkdir(parents=True)
    start = time.monotonic()
    record = dict(
        **job,
        trace_id=trace_id,
        execution='infra_error',
        verdict='ungraded',
        usage='none',
        coverage='partial',
        started_ns=time.time_ns(),
        cost_usd=None,
    )
    write(folder / 'start.json', record)
    frozen = store.get(task['input_ref'])
    limits = read(store.root / 'profile.json')['limits']
    try:
        with Box(image, frozen, store, truncation_mode=limits.get('truncation_mode', 'tail')) as box:
            record['setup_ms'] = ms(start)
            cap = Capture(store, folder, box, model, skill if job['arm'] == 'with' else '', limits=limits)
            requests, calls = cap.run(task)
            final = box.snapshot()
            write(folder / 'final.json', final)
            output = box.output(final)
            last = requests[-1]
            completed = last['finish_reason'] == 'stop' and not last.get('parse_error')
            record.update(
                output_ref=store.put(output),
                requests=len(requests),
                tools=len(calls),
                usage='injected' if any(r['skill_in_request'] for r in requests) else 'none',
                execution='completed' if completed else 'aborted',
                stop_reason=last.get('parse_error') or last['finish_reason'],
            )
        started = time.monotonic()
        grade = grade_many(image, task, frozen, [output])[0]
        write(folder / 'verification.json', grade)
        reply = last['message']['content'].strip()
        # This task asks for an exact filename. Any other claim needs manual audit.
        write(
            folder / 'reply_audit.json',
            dict(
                version='filename-v1',
                text=reply,
                status='confirmed' if completed and reply == 'fixed.xlsx' and output else 'review',
            ),
        )
        record.update(
            verdict=grade['verdict'],
            grading_ms=ms(started),
            input_tokens=sum((r.get('usage') or {}).get('prompt_tokens', 0) for r in requests),
            output_tokens=sum((r.get('usage') or {}).get('completion_tokens', 0) for r in requests),
            inference_ms=sum(r['elapsed_ms'] for r in requests),
            tools_ms=sum(c['elapsed_ms'] for c in calls),
        )
        return record
    except (KeyboardInterrupt, subprocess.TimeoutExpired, TimeoutError) as exc:
        record['execution'] = 'aborted' if isinstance(exc, KeyboardInterrupt) else 'timeout'
        record['error'] = type(exc).__name__
        raise
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {str(exc)[:350]}'
        raise
    finally:
        record['elapsed_ms'] = ms(start)
        append(store.root / 'traces.jsonl', record)
        print(' ', record['execution'], record['verdict'], trace_id, flush=True)


def collect(root, previous=None, *, remote_url=None, remote_model=None, remote_key_env='ROLO_REMOTE_API_KEY', repetitions=1, allow_loops=False, thinking=False):
    if bool(remote_url) != bool(remote_model):
        raise ValueError('--remote-url and --remote-model must be supplied together')
    image = image_id()
    root.mkdir(parents=True, exist_ok=False)
    store = Evidence(root)
    tasks, jobs, skill, teacher = freeze(
        store,
        image,
        remote_url=remote_url,
        remote_model=remote_model,
        repetitions=repetitions,
        allow_loops=allow_loops,
        thinking=thinking,
    )
    if previous:
        retries = {r['job_id']: r['trace_id'] for r in lines(previous / 'traces.jsonl')}
        require_same = read(previous / 'plan.json')['jobs']
        if jobs != require_same or lines(previous / 'tasks.jsonl') != list(tasks.values()):
            raise ValueError('retry batch must use the same jobs and inputs')
        write(root / 'retry.json', dict(previous_batch=previous.name, retries=retries))
        for job in jobs:
            if job['job_id'] in retries:
                job['retry_of'] = retries[job['job_id']]
    for task in tasks.values():
        result = gate(image, task, store.get(task['input_ref']))
        append(root / 'gates.jsonl', result)
        print(task['variant_id'], 'grading gate', result['passed'], flush=True)
        if not result['passed']:
            raise RuntimeError(f'grading gate blocked {task["task_id"]}')
    if remote_url:
        print(f'Using remote teacher {remote_model} at {remote_url}', flush=True)
        model = RemoteModel(remote_model, remote_url, os.environ.get(remote_key_env))
    else:
        print('Loading verified local teacher', flush=True)
        model = LocalModel(teacher, MODELS / 'teacher', thinking=thinking)
    for job in jobs:
        print(job['job_id'], job['task_id'], job['arm'], flush=True)
        try:
            attempt(store, image, tasks[job['task_id']], job, model, skill)
        except Exception as exc:
            print(f'  job failed ({type(exc).__name__}): {exc}', flush=True)
    write(root / 'collected.json', dict(finished_ns=time.time_ns(), attempts=len(lines(root / 'traces.jsonl'))))


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='new private run directory')
    parser.add_argument('--retry-batch', type=Path, help='link a fresh rerun to an interrupted batch')
    parser.add_argument('--remote-url', help='OpenAI-compatible base URL (e.g. Colab vLLM tunnel)')
    parser.add_argument('--remote-model', help='served model name on the remote endpoint')
    parser.add_argument('--remote-key-env', default='ROLO_REMOTE_API_KEY', help='env var holding remote bearer token')
    parser.add_argument('--repetitions', type=int, default=1, help='paired attempts per task')
    parser.add_argument('--allow-loops', action='store_true', help='allow Python loops to build Excel formulas')
    parser.add_argument('--thinking', action='store_true', help='enable teacher thinking mode for local MLX')
    args = parser.parse_args(argv)
    collect(
        args.out,
        args.retry_batch,
        remote_url=args.remote_url,
        remote_model=args.remote_model,
        remote_key_env=args.remote_key_env,
        repetitions=args.repetitions,
        allow_loops=args.allow_loops,
        thinking=args.thinking,
    )


if __name__ == '__main__':
    main()
