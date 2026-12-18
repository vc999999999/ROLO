"""Collect and verify local Pi trajectories with controlled tool observation removal."""

import argparse
import os
from pathlib import Path

from .. import CONFIG, MODELS
from ..checks import require
from ..inference import LocalModel
from ..sandbox import docker
from ..storage import lines, read
from .kv import MODES
from .trial import collect, demo, settings, validate, verify


def _parse_tolerance(raw):
    try:
        if '.' in raw:
            value = float(raw)
            if not 0.0 <= value < 1.0:
                raise ValueError('fractional control tolerance must be in [0, 1)')
            return value
        value = int(raw)
        if value < 0:
            raise ValueError('control tolerance must be non-negative')
        return value
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest='action', required=True)
    create = cmd.add_parser('collect', help='create a fresh private batch')
    create.add_argument('out', type=Path)
    source = create.add_mutually_exclusive_group(required=True)
    source.add_argument('--tasks', type=Path, help='local JSONL document or production tasks')
    source.add_argument('--demo', action='store_true', help='read the actual ROLO dependency lock')
    create.add_argument('--lock', type=Path, default=CONFIG / 'models.lock.json')
    create.add_argument('--weights', type=Path, default=MODELS / 'teacher')
    create.add_argument('--seed', type=int, default=3817)
    create.add_argument(
        '--thinking',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='use the local model’s explicit reasoning template (default: on)',
    )
    create.add_argument('--context', type=int, default=12288)
    create.add_argument(
        '--max-tokens', type=int, help='per-turn generation cap (default: 2048 with thinking, 1024 without)'
    )
    create.add_argument('--max-turns', type=int, default=12)
    create.add_argument(
        '--sweep',
        action='store_true',
        help='retest the same receipt at every subsequent decision up to fork_turn',
    )
    create.add_argument('--kv', choices=MODES, default='off')
    create.add_argument(
        '--kv-mib', type=int, default=256, help='hard cap on saved cache files across all tasks'
    )
    create.add_argument(
        '--control-tolerance',
        type=_parse_tolerance,
        default=0,
        help='max token difference (int, e.g. 8) or ratio in [0, 1) (e.g. 0.05) for pairing a control observation',
    )
    create.add_argument('--image', default=os.environ.get('ROLO_IMAGE', 'rolo-p0:1'))
    create.add_argument(
        '--dry-run', action='store_true', help='check inputs without loading a model or running tools'
    )
    check = cmd.add_parser('verify', help='check the external signature and reconstruct the views offline')
    check.add_argument('out', type=Path)
    check.add_argument('--key', required=True, type=Path)
    check.add_argument('--tokenizer-dir', type=Path, default=MODELS / 'teacher')
    args = cli.parse_args(argv)
    if args.action == 'verify':
        print(verify(args.out, args.key, args.tokenizer_dir))
        return
    tasks = demo() if args.demo else lines(args.tasks)
    validate(tasks)
    require(args.kv_mib >= 0, 'negative snapshot budget')
    spec = read(args.lock)['teacher']
    need_docker = any('documents' not in task for task in tasks)
    require(not args.out.exists() and not args.out.is_symlink(), 'refusing to overwrite output')
    pub = args.out.with_name(args.out.name + '.pub')
    require(not pub.exists() and not pub.is_symlink(), 'public key path occupied')
    if need_docker:
        require(args.image and not args.image.startswith('-'), 'invalid local image')
    cfg = settings(
        spec,
        args.seed,
        args.thinking,
        args.max_turns,
        args.context,
        args.kv,
        args.kv_mib * 1024**2,
        None,
        sweep=args.sweep,
        max_tokens=args.max_tokens,
        control_tolerance=args.control_tolerance,
    )
    if args.dry_run:
        print(f'{len(tasks)} tasks, teacher={spec["id"]}, Docker={need_docker}, KV={args.kv}, no execution')
        return
    if need_docker:
        cfg['image'] = docker('image', 'inspect', args.image, '--format', '{{.Id}}').decode().strip()
    model = LocalModel(spec, args.weights, args.thinking, session_seed=args.seed, context_limit=args.context)
    print(collect(args.out, tasks, cfg, model))


if __name__ == '__main__':
    os.umask(0o077)
    main()
