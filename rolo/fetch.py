"""Fetch the public MLX snapshots. Never run code from a model repository."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from . import CONFIG, MODELS


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(lock, root):
    root.mkdir(parents=True, exist_ok=True)

    def download(item):
        name, digest = item
        dest = root / name
        if dest.exists() and sha(dest) == digest:
            return
        partial = dest.with_suffix(dest.suffix + '.part')
        url = f'{lock["source"]}/resolve/{lock["revision"]}/{name}'
        subprocess.run(
            [
                'curl',
                '--proto',
                '=https',
                '-fsSL',
                '--retry',
                '5',
                '--speed-limit',
                '1024',
                '--speed-time',
                '60',
                '-C',
                '-',
                '-o',
                str(partial),
                url,
            ],
            check=True,
        )
        if sha(partial) != digest:
            raise ValueError(f'Checksum failed for {partial}')
        partial.replace(dest)
        print('verified', dest, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, lock['sha256'].items()))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['teacher', 'student'])
    parser.add_argument('--lock', type=Path, default=CONFIG / 'models.lock.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--tokenizer-only', action='store_true', help='skip weights for local tests')
    args = parser.parse_args(argv)
    spec = json.loads(args.lock.read_text())[args.role]
    if args.role == 'student' or args.tokenizer_only:
        # Only live collection needs teacher weights. Student weights are never used.
        spec['sha256'] = {k: v for k, v in spec['sha256'].items() if 'safetensors' not in k}
    fetch(spec, args.out or MODELS / args.role)


if __name__ == '__main__':
    main()
