"""Seal and verify a private P0 collection. The trusted public key lives outside it."""

import argparse
import json
import os
from pathlib import Path
import shutil

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from . import CONFIG, MODELS, ROOT
from .audit import ledger, load_tokenizer, metrics, trajectory_rows
from .checks import checked_tree, detached, reconcile, require, snapshot_gaps
from .fetch import sha
from .inference import render_request
from .labels import method_issue, render, superseded_outputs, targets
from .replay import normalized
from .sandbox import grade_many, image_id
from .storage import Evidence, canonical, digest, lines, read, write


def inventory(root):
    result = {}
    for f in sorted(root.rglob('*')):
        rel = f.relative_to(root).as_posix()
        require(not f.is_symlink() and f.resolve().is_relative_to(root.resolve()), 'unsafe path ' + rel)
        if f.is_dir() or rel in ('manifest.json', 'manifest.sig'):
            continue
        require(f.is_file(), 'special inode ' + rel)
        result[rel] = dict(bytes=f.stat().st_size, sha256=sha(f))
    return result


def verify_signature(root, pubkey):
    require(not pubkey.resolve().is_relative_to(root.resolve()), 'public key must be external')
    for name in ('manifest.json', 'manifest.sig'):
        require(not (root / name).is_symlink(), 'symlinked manifest')
    Ed25519PublicKey.from_public_bytes(pubkey.read_bytes()).verify(
        (root / 'manifest.sig').read_bytes(), (root / 'manifest.json').read_bytes()
    )
    manifest = read(root / 'manifest.json')
    require(
        manifest['schema'] == 'rolo-private-p0/1' and manifest['key_id'] == digest(pubkey.read_bytes()),
        'manifest version or signing key mismatch',
    )
    entries = manifest['files']
    actual = inventory(root)
    for name in entries.keys() | actual.keys():
        require(entries.get(name) == actual.get(name), f'inventory or SHA-256 mismatch {name}')


def indexed(path, field):
    rows = lines(path)
    result = {x[field]: x for x in rows}
    require(len(rows) == len(result), 'duplicate ID ' + str(path))
    return result


def seal_record(e, path, key_id):
    gaps = snapshot_gaps(e, path)
    return dict(
        source=read(path / 'source.json'),
        source_reconciled=True,
        coverage='partial' if gaps else 'complete',
        gaps=gaps,
        protocol='p0-steps-v1',
        signing_key_id=key_id,
    )


def validate(root, regrade=False):
    tasks, traces = ledger(root)
    e = Evidence(root)
    src = read(root / 'sources.json')
    fixture = read(root / 'plan.json')['fixture']
    is_remote = src['teacher'].get('provider') == 'remote_openai'
    if not fixture and not is_remote:
        teacher = load_tokenizer(src['teacher'], root / 'teacher-tokenizer')
    skill = e.get(src['skill']['content_ref']).decode()
    require(src['skill']['revision'] == src['skill']['content_ref']['sha256'], 'Skill revision')
    env = read(root / 'environment.json')
    for ref in env['code'].values():
        e.get(ref)
    if src['teacher'].get('model_card_ref'):
        e.get(src['teacher']['model_card_ref'])
    manifest = read(root / 'manifest.json') if (root / 'manifest.json').exists() else None
    if regrade:
        require(image_id() == env['image'], 'image digest mismatch')
        require(sha(ROOT / 'rolo/grade.py') == env['code']['rolo/grade.py']['sha256'], 'grader drift')
    report = read(root / 'quality/metrics.json')
    require(all(report[k] == v for k, v in metrics(traces).items()), 'aggregate counts mismatch')
    decisions = indexed(root / 'quality/decisions.jsonl', 'trace_id')
    require(set(decisions) == {t['trace_id'] for t in traces}, 'missing decision')
    sample_ids = {r['sample_id'] for r in decisions.values() if 'sample_id' in r}
    require(len(sample_ids) == report['review_samples'] and report['training_samples'] == 0, 'sample count')
    require(
        not any((root / p).exists() for p in ('training', 'public')), 'training or publication out of scope'
    )
    require(bool(sample_ids) == (root / 'review').exists(), 'unexpected or missing review data')
    if sample_ids:
        tokenizer = load_tokenizer(src['tokenizer'], root / 'tokenizer')
        data = {}
        for name in ('samples', 'supervision', 'tokens', 'lineage'):
            data[name] = indexed(root / 'review' / (name + '.jsonl'), 'sample_id')
            require(set(data[name]) == sample_ids, 'sample/label mismatch ' + name)
    require(
        report['replay_passed'] == sum(r['replay_status'] == 'passed' for r in decisions.values()),
        'replay counts',
    )
    require(
        report['malformed_tool_outputs'] == sum(len(d['parse_errors']) for d in decisions.values())
        and report['supervised_tokens'] == sum(d.get('supervised_tokens', 0) for d in decisions.values())
        and report['terminal_supervised']
        == sum(bool(d.get('terminal_supervised')) for d in decisions.values()),
        'review metrics',
    )
    regraded = 0
    for t in traces:
        tid = t['trace_id']
        task = tasks[t['task_id']]
        folder = root / 'evidence/runs' / tid
        decision = decisions[tid]
        if manifest:
            record = seal_record(e, folder, manifest['key_id'])
            require(read(folder / 'seal.json') == record, 'seal mismatch')
            require(not record['gaps'] or 'sample_id' not in decision, 'nonrecoverable sample')
        require(
            decision['eligibility']['training'] in ('review', 'rejected')
            and decision['eligibility']['publication'] == 'rejected',
            'ineligible approval',
        )
        require(all(decision[k] == t[k] for k in ('task_id', 'usage', 'arm', 'verdict')), 'decision provenance')
        history, tools, requests, steps = reconcile(e, t, task, skill)
        for r in requests:
            req = json.loads(e.get(r['request_ref']))
            if fixture or is_remote:
                if fixture:
                    require(req['model'] == 'fixture', 'real traffic in fixture')
                else:
                    require(req['model'] == src['teacher']['id'], 'unexpected teacher')
                continue
            require(req['model'] == src['teacher']['id'], 'unexpected teacher')
            generation = json.loads(e.get(r['generation_ref']))
            teacher_thinking = read(root / 'profile.json').get('teacher_thinking', False)
            ids = teacher.encode(render_request(teacher, req, thinking=teacher_thinking), add_special_tokens=False)
            require(ids == generation['input_ids'], 'teacher input tokens ' + r['request_id'])
            tokens = generation['token_ids']
            if generation['finish_reason'] == 'stop':
                require(tokens[-1] in teacher.all_special_ids, 'missing stop token')
                tokens = tokens[:-1]
            require(
                teacher.decode(tokens, clean_up_tokenization_spaces=False) == generation['output'],
                'teacher output tokens ' + r['request_id'],
            )
        traj = lines(root / 'trajectories' / (tid + '.jsonl'))
        require(list(trajectory_rows(e, t, requests, steps)) == traj, 'trajectory')
        errors = [
            dict(request_id=row['request_id'], reason=row['parse_error']) for row in traj if row['parse_error']
        ]
        require(
            decision['parse_errors'] == errors and not (errors and 'sample_id' in decision),
            'malformed tool output',
        )
        if t['verdict'] == 'pass' and t['execution'] == 'completed' and not errors:
            issue = method_issue(task, steps)
            require(
                decision.get('method_issue') == issue and not (issue and 'sample_id' in decision),
                'method eligibility mismatch',
            )
        checks = [read(folder / 'verification.json')]
        outputs = [e.get(t['output_ref'])]
        if decision['replay_status'] == 'passed':
            (rec,) = lines(folder / 'replay.jsonl')
            require(
                t['arm'] == 'with'
                and t['usage'] == 'injected'
                and t['verdict'] == 'pass'
                and rec['replay_status'] == 'passed'
                and rec['verification']['verdict'] == 'pass',
                'inadmissible replay',
            )
            require(
                len(steps) == len(rec['steps']) and rec['initial'] == read(folder / 'initial.json'),
                'replay state or count',
            )
            tree = rec['initial']
            for original, replayed in zip(steps, rec['steps']):
                require(replayed['before'] == tree, 'replay snapshot continuity')
                tree = replayed['after']
                require(
                    checked_tree(e, tree)['work/input.xlsx']['ref']['sha256'] == task['input_sha256'],
                    'replay input changed',
                )
                require(
                    replayed['matched']
                    and all(original[k] == replayed[k] for k in ('call_id', 'name', 'args', 'exit_code')),
                    'replay actions',
                )
                require(
                    normalized(e.get(original['model_visible_output_ref']).decode())
                    == normalized(e.get(replayed['tool_result_ref']).decode()),
                    'replay feedback',
                )
            require(
                checked_tree(e, tree)['work/fixed.xlsx']['ref'] == rec['output_ref'], 'replay artifact mismatch'
            )
            checks.append(rec['verification'])
            outputs.append(e.get(rec['output_ref']))
        if regrade:
            grades = grade_many(env['image'], task, e.get(task['input_ref']), outputs)
            require(
                checks == grades and all(r['verdict'] != 'ungraded' for r in grades),
                'independent regrade mismatch ' + tid,
            )
            regraded += len(grades)
        if 'sample_id' not in decision:
            continue
        sid = decision['sample_id']
        sample = data['samples'][sid]
        require(
            sample['trace_id'] == tid
            and sample['task_id'] == task['task_id']
            and sample['template_id'] == task['template_id']
            and sample['split'] == task['split']
            and sample['fixture'] is fixture
            and sample['requires_original_skill'] is False
            and sample['eligibility'] == 'review'
            and decision['replay_status'] == 'passed',
            'sample provenance',
        )
        messages, rebuilt = detached(history, tools, skill, read(root / 'profile.json')['system'])
        require(sample['messages'] == messages and sample['tools'] == rebuilt, 'transformed context')
        labels, _ = targets(
            messages,
            steps,
            read(folder / 'reply_audit.json')['status'],
            superseded=superseded_outputs(e, steps),
        )
        require(
            labels['target_call_ids'] and decision['terminal_supervised'] == labels['terminal_supervised'],
            'missing targets or terminal mismatch',
        )
        require(data['supervision'][sid] == dict(sample_id=sid, **labels), 'supervision')
        require(
            data['tokens'][sid]['supervised_tokens'] == decision['supervised_tokens']
            and data['tokens'][sid] == dict(sample_id=sid, **render(tokenizer, messages, rebuilt, labels)),
            'rendered masks',
        )
        link = data['lineage'][sid]
        require(
            link['trace_id'] == tid
            and link['request_ids'] == [r['request_id'] for r in requests]
            and link['replay_status'] == 'passed'
            and link['removed'] == ['system.skill_suffix']
            and link['input_hash'] == digest(canonical(messages))
            and link['action_hash'] == digest(canonical([s['args'] for s in steps])),
            'lineage',
        )
    return dict(
        attempts=len(traces),
        sample_count=len(sample_ids),
        regraded=regraded,
        replay_passed=report['replay_passed'],
        training_performed=False,
    )


def seal(root, pubkey):
    require(not pubkey.resolve().is_relative_to(root.resolve()), 'public key must be external')
    require(
        not pubkey.exists() and not (root / 'manifest.json').exists() and not (root / 'manifest.sig').exists(),
        'refusing to overwrite',
    )
    inventory(root)
    src = read(root / 'sources.json')
    for key_name, role, folder in [
        ('tokenizer', 'student', 'tokenizer'),
        ('teacher', 'teacher', 'teacher-tokenizer'),
    ]:
        if not src[key_name]['sha256']:
            continue
        token_dir = root / folder
        token_dir.mkdir(exist_ok=True)
        for name in src[key_name]['sha256']:
            require(Path(name).name == name, 'unsafe tokenizer filename')
            if 'safetensors' not in name:
                shutil.copyfile(MODELS / role / name, token_dir / name)
    result = validate(root)
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes_raw()
    key_id = digest(public)
    reader = root / 'reader'
    (reader / 'rolo').mkdir(parents=True, exist_ok=True)
    for source in (ROOT / 'rolo').glob('*.py'):
        shutil.copyfile(source, reader / 'rolo' / source.name)
    shutil.copyfile(CONFIG / 'requirements-reader.lock', reader / 'requirements.lock')
    shutil.copyfile(ROOT / 'docs/offline.md', root / 'REPRODUCE.md')
    e = Evidence(root)
    for trace in lines(root / 'traces.jsonl'):
        path = root / 'evidence/runs' / trace['trace_id']
        write(path / 'seal.json', seal_record(e, path, key_id))
    write(
        root / 'manifest.json',
        dict(
            schema='rolo-private-p0/1',
            files=inventory(root),
            batch_id=read(root / 'plan.json')['batch_id'],
            key_id=key_id,
            scope='local collection only',
        ),
    )
    with pubkey.open('xb') as f:
        f.write(public)
    with (root / 'manifest.sig').open('xb') as f:
        f.write(key.sign((root / 'manifest.json').read_bytes()))
    verify_signature(root, pubkey)
    return result


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--key', type=Path, required=True, help='external trusted public key (raw Ed25519)')
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '--seal', action='store_true', help='create a one-time key and seal after local collection'
    )
    group.add_argument('--regrade', action='store_true', help='also recompute all artifact verdicts in Docker')
    args = parser.parse_args()
    if args.seal:
        result = seal(args.batch, args.key)
    else:
        verify_signature(args.batch, args.key)
        result = validate(args.batch, args.regrade)
    print(json.dumps(result))
