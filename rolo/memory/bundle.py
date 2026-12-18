"""Review and sign one memory trial or verify it without invoking the original model."""

import argparse
import json
import os
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .. import CONFIG, ROOT
from ..checks import require
from ..fetch import sha
from ..manifest import inventory, sign_inventory, verify_signature
from ..storage import read
from .audit import evaluate
from .report import views

SCHEMA = 'rolo-private-memory/1'


def checked_views(root, tokenizer_dir=None):
    tokenizer = None
    if tokenizer_dir:
        from transformers import AutoTokenizer

        for name, digest in read(root / 'environment.json')['teacher']['sha256'].items():
            require(Path(name).name == name, 'tokenizer filename')
            if 'safetensors' not in name:
                require(sha(tokenizer_dir / name) == digest, 'teacher tokenizer ' + name)
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir, local_files_only=True, trust_remote_code=False
        )
    writes, decisions, metrics = evaluate(root, tokenizer)
    return views(writes, decisions, metrics), metrics


def verify(root, key, tokenizer_dir=None):
    verify_signature(root, key, schema=SCHEMA)
    data, metrics = checked_views(root, tokenizer_dir)
    for relative, value in data.items():
        require((root / relative).read_bytes() == value, 'view differs from replay: ' + relative)
    return metrics


def add_reader(root):
    target = root / 'reader/rolo'
    (target / 'memory').mkdir(parents=True, exist_ok=False)
    files = (
        '__init__.py',
        'manifest.py',
        'checks.py',
        'storage.py',
        'capture.py',
        'inference.py',
        'responses.py',
        'fetch.py',
        'sandbox.py',
    )
    for name in files:
        shutil.copyfile(ROOT / 'rolo' / name, target / name)
    for name in (
        '__init__.py',
        'audit.py',
        'bundle.py',
        'pilot.py',
        'protocol.py',
        'scoring.py',
        'report.py',
        'report.html',
    ):
        shutil.copyfile(Path(__file__).with_name(name), target / 'memory' / name)
    lock = (CONFIG / 'requirements-reader.lock').read_text().splitlines()
    (dep,) = [item for item in lock if item.startswith('cryptography==')]
    (root / 'reader/requirements.txt').write_text(dep + '\n')
    shutil.copyfile(ROOT / 'docs/memory.md', root / 'DESIGN.md')
    shutil.copyfile(Path(__file__).with_name('README.md'), root / 'README.md')


def seal(root, key, tokenizer_dir=None):
    archive = root.with_name(root.name + '.zip')
    require(
        key.resolve().parent == root.resolve().parent and key.name == root.name + '.pub',
        'seal requires a sibling <batch>.pub',
    )
    require(
        not any(
            f.exists()
            for f in (
                key,
                archive,
                root / 'manifest.sig',
                root / 'manifest.json',
                root / 'data',
                root / 'reader',
            )
        ),
        'refusing to overwrite',
    )
    inventory(root)
    data, _ = checked_views(root, tokenizer_dir)
    for name, value in data.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            f.write(value)
    add_reader(root)
    env = read(root / 'environment.json')
    scope = (
        'private memory evaluation only'
        if env.get('external_plan')
        else 'private synthetic memory evaluation only'
    )
    sign_inventory(
        root,
        key,
        Ed25519PrivateKey.generate(),
        schema=SCHEMA,
        batch_id=root.name,
        scope=scope,
    )
    metrics = verify(root, key)
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED, compresslevel=6) as z:
        z.write(key, key.name)
        for path in sorted(root.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(root.parent))
    return metrics


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--key', required=True, type=Path)
    parser.add_argument('--seal', action='store_true', help='create the review views, signature and archive')
    parser.add_argument(
        '--tokenizer-dir', type=Path, help='also reconstruct teacher token IDs from a locked local tokenizer'
    )
    args = parser.parse_args()
    result = (seal if args.seal else verify)(args.batch, args.key, args.tokenizer_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
