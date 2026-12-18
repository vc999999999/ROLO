"""Export a SkillFlux candidate public training package from a verified private batch."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import time

from . import CONFIG, ROOT
from .checks import require
from .fetch import sha
from .skillflux_config import load as load_skillflux
from .storage import canonical, lines, read
from .tasks import task as make_task

SECRET_OR_LEAK = re.compile(
    r'/users/|authorization:|api[_-]?key|bearer\s+[a-z0-9._-]+|ledger-audit|\bskill\b|<think>|<\|im_(?:start|end)\|>',
    re.I,
)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        for row in rows:
            f.write(canonical(row) + b'\n')


def check_rights(sources):
    for role in ('teacher', 'skill', 'task', 'artifacts'):
        uses = sources.get(role, {}).get('allowed_uses', {})
        require(
            uses.get('training') is True and uses.get('redistribution') is True,
            f'unauthorized for public export: {role} lacks explicit training/redistribution rights',
        )


def scan_public_payload(obj, label):
    text = json.dumps(obj, ensure_ascii=False)
    m = SECRET_OR_LEAK.search(text)
    require(m is None, f'sensitive or residual content in {label}: {m.group(0) if m else ""}')


def build_public_eval(out_dir):
    from openpyxl import Workbook
    from .tasks import decorate

    wb = Workbook()
    ws = wb.active
    ws.title = 'PublicCheck'
    ws.append(['Type', 'Item', 'Amount'])
    ws.append(['Charge', 'P-01', 150])
    ws.append(['Refund', 'P-02', 40])
    ws.append(['Void', 'P-03', 99])
    ws.append(['Charge', 'P-04', 90])
    ws.append(['Subtotal', 'Section 1', '=SUM(C2:C4)'])
    decorate(ws['C6'])
    ws.append(['Grand Total', 'Overall', '=C6'])
    decorate(ws['C7'])

    targets = {'C6': {'C2': 1, 'C3': -1, 'C5': 1}, 'C7': {'C2': 1, 'C3': -1, 'C5': 1}}
    preview = '\n'.join(
        ' | '.join(f'{c.coordinate}: {"?" if c.data_type == "f" else c.value}' for c in row) for row in ws
    )
    prompt = (
        'Repair input.xlsx (active sheet PublicCheck) with openpyxl and save a copy as fixed.xlsx. '
        'All existing formulas are wrong. They are marked ? in this preview.\n\n'
        f'{preview}\n\n'
        'Replace each ? with a live Excel formula using the cell addresses above. '
        'Add each Charge, subtract each Refund, skip each Void. '
        'Grand Total counts every section exactly once. When finished reply only with the output filename.'
    )
    t, blob = make_task('public-ledger-eval', 'eval-01', prompt, wb, targets, ['C4'], 'public_eval')
    inputs_dir = out_dir / 'evaluation/inputs'
    inputs_dir.mkdir(parents=True, exist_ok=True)
    (inputs_dir / 'eval-01.xlsx').write_bytes(blob)
    row = {
        'task_id': t['task_id'],
        'template_id': t['template_id'],
        'prompt': t['prompt'],
        'input_file': 'eval-01.xlsx',
        'input_sha256': t['input_sha256'],
        'targets': t['targets'],
        'ignored': t['ignored'],
    }
    write_jsonl(out_dir / 'evaluation/tasks.jsonl', [row])
    return 1


def export_public(batch, out_dir, *, slug='ledger-formula-repair', version='0.1.0', allow_fixture=False):
    require(not out_dir.exists(), f'output directory already exists: {out_dir}')
    sources = read(batch / 'sources.json')
    check_rights(sources)

    plan = read(batch / 'plan.json')
    if not allow_fixture:
        require(not plan.get('fixture'), 'refusing to export fixture batch without --allow-fixture')

    review_dir = batch / 'review'
    require((review_dir / 'samples.jsonl').exists(), 'no review samples to export')
    samples = lines(review_dir / 'samples.jsonl')
    supervisions = {r['sample_id']: r for r in lines(review_dir / 'supervision.jsonl')}
    lineages = {r['sample_id']: r for r in lines(review_dir / 'lineage.jsonl')}
    decisions = {r['trace_id']: r for r in lines(batch / 'quality/decisions.jsonl')}

    train_rows, val_rows, sup_rows, lin_rows, ver_rows = [], [], [], [], []
    seen_ver = set()

    for s in samples:
        sid = s['sample_id']
        tid = s['trace_id']
        dec = decisions[tid]
        require(dec['replay_status'] == 'passed', f'sample {sid} did not pass replay')
        require(s.get('requires_original_skill') is False, f'sample {sid} requires original skill')
        scan_public_payload(s, sid)
        row = {
            'sample_id': sid,
            'trace_id': tid,
            'task_id': s['task_id'],
            'template_id': s['template_id'],
            'split': s['split'],
            'view': s['view'],
            'skill_type': s['skill_type'],
            'fixture': bool(s.get('fixture', False)),
            'messages': s['messages'],
            'tools': s['tools'],
        }
        if s['split'] == 'validation':
            val_rows.append(row)
        else:
            train_rows.append(row)
        sup_rows.append(supervisions[sid])
        lin = lineages[sid]
        lin_rows.append(
            {
                'sample_id': sid,
                'trace_id': tid,
                'task_id': s['task_id'],
                'template_id': s['template_id'],
                'source_id': sources['skill']['skill_id'],
                'skill_id': sources['skill']['skill_id'],
                'skill_revision': sources['skill']['revision'],
                'transform_version': lin['transform_version'],
                'transform_kind': lin['transform_kind'],
                'replay_status': lin['replay_status'],
                'verification_id': tid,
                'trace_url': None,
            }
        )
        if tid not in seen_ver:
            seen_ver.add(tid)
            ver = read(batch / 'evidence/runs' / tid / 'verification.json')
            ver_rows.append(
                {
                    'verification_id': tid,
                    'trace_id': tid,
                    'grader_id': 'ledger-libreoffice-v1',
                    'grader_version': '1',
                    'verdict': ver['verdict'],
                    'checks_count': len(ver.get('checks', [])),
                }
            )

    require(train_rows, 'no training samples exported')
    out_dir.mkdir(parents=True)
    write_jsonl(out_dir / 'data/train.jsonl', train_rows)
    write_jsonl(out_dir / 'data/validation.jsonl', val_rows)
    preview_rows = train_rows[:1]
    write_jsonl(out_dir / 'data/preview.jsonl', preview_rows)
    write_jsonl(out_dir / 'labels/supervision.jsonl', sup_rows)
    write_jsonl(out_dir / 'evidence/lineage.jsonl', lin_rows)
    write_jsonl(out_dir / 'evidence/verification.jsonl', ver_rows)

    batch_profile = read(batch / 'profile.json')
    lock = read(CONFIG / 'models.lock.json')['student']
    skillflux = load_skillflux()
    base_model = skillflux['base_model']
    base_revision = None
    profile_id = skillflux['profile_id']
    profile_dir = out_dir / 'profiles' / profile_id
    profile_dir.mkdir(parents=True)
    profile_json = {
        'profile_id': profile_id,
        'base_model': base_model,
        'revision': base_revision,
        'tokenizer_lock': lock,
        'tool_protocol': batch_profile['protocol'],
        'required_tools': batch_profile['tools'],
        'system': batch_profile['system'],
        'max_length': 4096,
        'runtime_dependencies': ['python>=3.10', 'openpyxl', 'torch', 'transformers', 'peft'],
        'evidence_level': 'untested',
        'entrypoints': {
            'prepare': {'script': 'scripts/prepare.py', 'args': ['--profile', profile_id]},
            'train': {'script': 'scripts/train.py', 'args': ['--profile', profile_id]},
            'evaluate': {'script': 'scripts/evaluate.py', 'args': ['--profile', profile_id]},
        },
    }
    (profile_dir / 'profile.json').write_text(json.dumps(profile_json, ensure_ascii=False, indent=2) + '\n')
    (profile_dir / 'recipe.yaml').write_text(
        f'base_model: {base_model}\n'
        f'revision: {base_revision}\n'
        'method: lora\n'
        'lora_r: 16\n'
        'lora_alpha: 32\n'
        'learning_rate: 2.0e-4\n'
        'epochs: 3\n'
        'batch_size: 1\n'
        'grad_accum: 4\n'
        'seed: 42\n'
    )
    (profile_dir / 'requirements.lock').write_text(
        'openpyxl>=3.1.0\ntransformers>=4.51.0\npeft>=0.15.0\naccelerate>=1.0.0\ntorch>=2.4.0\n'
    )

    scripts_dir = out_dir / 'scripts'
    scripts_dir.mkdir()
    for name in ('prepare.py', 'train.py', 'evaluate.py'):
        shutil.copyfile(ROOT / 'rolo/public_scripts' / name, scripts_dir / name)

    eval_tasks = build_public_eval(out_dir)

    metrics = read(batch / 'quality/metrics.json')
    (out_dir / 'reports').mkdir()
    (out_dir / 'reports/quality.json').write_text(
        json.dumps(
            {
                'attempts': metrics['attempts'],
                'review_samples': len(samples),
                'exported_train': len(train_rows),
                'exported_validation': len(val_rows),
                'preview_samples': len(preview_rows),
                'replay_passed': metrics['replay_passed'],
                'cost_usd': metrics.get('cost_usd'),
            },
            ensure_ascii=False,
            indent=2,
        )
        + '\n'
    )
    (out_dir / 'reports/evaluation.json').write_text(
        json.dumps(
            {
                'profile_id': profile_id,
                'evaluation_scope': 'public_candidate_untested',
                'requires_original_skill': False,
                'status': 'untested',
                'public_eval_tasks': eval_tasks,
            },
            ensure_ascii=False,
            indent=2,
        )
        + '\n'
    )
    (out_dir / 'dataset_card.json').write_text(
        json.dumps(
            {
                'slug': slug,
                'version': version,
                'view': 'skill_distilled',
                'requires_original_skill': False,
                'teacher_model': sources['teacher']['id'],
                'base_student': base_model,
            },
            ensure_ascii=False,
            indent=2,
        )
        + '\n'
    )
    (out_dir / 'README.md').write_text(
        f'# {slug} ({version})\n\n'
        'Candidate SkillFlux Route-B dataset (`skill_distilled`, `requires_original_skill=false`).\n\n'
        '## Quickstart\n\n'
        '```sh\n'
        'python3 scripts/prepare.py --out-dir prepared\n'
        'python3 scripts/train.py --prepared-dir prepared --output-dir output/adapter\n'
        'python3 scripts/evaluate.py --mode base --out eval_base.json\n'
        'python3 scripts/evaluate.py --mode adapter --adapter-dir output/adapter --out eval_adapter.json\n'
        '```\n'
    )
    (out_dir / 'LICENSE').write_text(f'Terms: {sources["skill"]["terms"]}\n')

    files = []
    for p in sorted(out_dir.rglob('*')):
        if p.is_dir() or p.name == 'manifest.json':
            continue
        rel = p.relative_to(out_dir).as_posix()
        files.append(
            {
                'path': rel,
                'bytes': p.stat().st_size,
                'sha256': sha(p),
                'authorized': True,
            }
        )

    manifest = {
        'schema_version': 2,
        'slug': slug,
        'version': version,
        'published_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'data_mode': 'candidate',
        'view': 'skill_distilled',
        'requires_original_skill': False,
        'required_tools': [t['name'] for t in batch_profile['tools']],
        'runtime_dependencies': profile_json['runtime_dependencies'],
        'license': sources['skill']['terms'],
        'allowed_uses': sources['skill']['allowed_uses'],
        'splits': {
            'train': {
                'paths': ['data/train.jsonl'],
                'unique_samples': len(train_rows),
                'template_count': len({r['template_id'] for r in train_rows}),
            },
            'validation': {
                'paths': ['data/validation.jsonl'],
                'unique_samples': len(val_rows),
                'template_count': len({r['template_id'] for r in val_rows}),
            },
            'preview': {
                'paths': ['data/preview.jsonl'],
                'unique_samples': len(preview_rows),
            },
        },
        'default_profile_id': profile_id,
        'profiles': [
            {
                'profile_id': profile_id,
                'base_model': base_model,
                'revision': base_revision,
                'profile_path': f'profiles/{profile_id}/profile.json',
                'recipe_path': f'profiles/{profile_id}/recipe.yaml',
                'evidence_level': 'untested',
                'report_path': 'reports/evaluation.json',
            }
        ],
        'files': files,
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path, help='audited private batch directory')
    parser.add_argument('out', type=Path, help='output candidate public package directory')
    parser.add_argument('--slug', default='ledger-formula-repair')
    parser.add_argument('--version', default='0.1.0')
    parser.add_argument('--allow-fixture', action='store_true')
    args = parser.parse_args(argv)
    result = export_public(args.batch, args.out, slug=args.slug, version=args.version, allow_fixture=args.allow_fixture)
    print(json.dumps({'slug': result['slug'], 'version': result['version'], 'files': len(result['files'])}))


if __name__ == '__main__':
    main()
