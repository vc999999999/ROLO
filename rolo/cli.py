"""Unified ROLO command line. Each subcommand forwards its remaining arguments to the module's main.

Core commands cover the local trajectory / counterfactual-masking workflow.
Advanced commands (release pipeline, public export, external memory) are optional
and need extra setup; see docs/advanced.md, docs/production.md and docs/memory.md.

All target modules are imported lazily so `rolo --help` works even when optional
heavy dependencies (MLX, torch, ...) are not installed.
"""

import argparse
import importlib
import sys

# name -> (module, entry, accepts_argv, help). accepts_argv=False means the
# module's main() takes no argv parameter and reads sys.argv itself.
CORE = {
    'demo': ('rolo.demo', 'main', True, 'run the offline demo (small local model, no Docker)'),
    'retention': ('rolo.retention.__main__', 'main', True, 'counterfactual retention trials (collect / verify)'),
    'collect': ('rolo.collect', 'main', True, 'collect a private batch of tool trajectories'),
    'grade': ('rolo.grade', 'main', True, 'grade submissions from stdin (JSONL protocol)'),
    'inspect': ('rolo.inspect', 'main', True, 'verify and inspect a sealed batch, restore workspace steps'),
    'verify': ('rolo.verify', 'main', True, 'seal or validate a private batch against a trusted key'),
    'audit': ('rolo.audit', 'main', True, 'audit a collected batch and build review metrics'),
    'fetch': ('rolo.fetch', 'main', True, 'download locked teacher/student model files'),
}
ADVANCED = {
    'release': ('rolo.production.release', 'main', False, 'sign and export a reviewed public release'),
    'export': ('rolo.export_public', 'main', True, 'build a candidate public package from an audited batch'),
    'memory': ('rolo.memory.collect', 'main', True, 'collect an external-memory trial batch'),
    'production-collect': ('rolo.production.collect', 'main', True, 'collect a frozen production queue'),
    'production-audit': ('rolo.production.audit', 'main', False, 'reconcile and grade a production run'),
    'production-pilot': ('rolo.production.pilot', 'main', False, 'freeze selected questions into a clean pilot'),
    'production-preview': ('rolo.production.preview', 'main', False, 'create a private review packet'),
    'production-review': ('rolo.production.review', 'main', False, 'bind an editorial decision to a reviewed run'),
    'production-verify-release': ('rolo.production.verify_release', 'main', False, 'verify a signed release ZIP'),
}


def dispatch(name, rest):
    module_path, entry, accepts_argv, _ = (CORE | ADVANCED)[name]
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name == module_path or module_path.startswith((exc.name or '') + '.'):
            raise SystemExit(
                f'rolo {name}: module {module_path} is not available in this installation ({exc}).'
            ) from exc
        raise SystemExit(
            f'rolo {name}: missing optional dependency for {module_path}: {exc}. '
            f'Install the matching extra, e.g. pip install "rolo[mlx]".'
        ) from exc
    main = getattr(module, entry)
    if accepts_argv:
        return main(rest)
    # Legacy entry points parse sys.argv themselves; forward the remaining arguments.
    saved = sys.argv
    try:
        sys.argv = [f'rolo {name}', *rest]
        return main()
    finally:
        sys.argv = saved


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='rolo',
        description=__doc__.splitlines()[0],
        epilog=(
            'advanced/optional commands (heavy setup, not needed for the core workflow):\n'
            + '\n'.join(f'  {name:<26} {help_text}' for name, (_, _, _, help_text) in ADVANCED.items())
            + '\n\nRun "rolo <command> --help" for per-command options.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest='command', metavar='<command>')
    for name, (_, _, _, help_text) in CORE.items():
        commands.add_parser(name, help=help_text, add_help=False)
    for name, (_, _, _, help_text) in ADVANCED.items():
        commands.add_parser(name, help=f'(advanced) {help_text}', add_help=False)
    args, rest = parser.parse_known_args(argv)
    if args.command is None:
        parser.print_help()
        raise SystemExit(2)
    dispatch(args.command, rest)
    # Entry points may return payloads (e.g. rolo.demo returns a report dict);
    # a console script must still exit 0 on success, so do not return the value.
    return None


if __name__ == '__main__':
    main()