"""Private append-only evidence, using content addresses relative to one batch."""

import hashlib
import json
import os
from pathlib import Path
import time


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('xb') as f:
        f.write(canonical(obj) + b'\n')


def append(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('ab') as f:
        f.write(canonical(obj) + b'\n')
        f.flush()
        os.fsync(f.fileno())


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def read(path):
    return json.loads(path.read_bytes())


class Evidence:
    def __init__(self, root):
        self.root = Path(root)
        self.blobs = self.root / 'evidence/blobs/sha256'
        self.blobs.mkdir(parents=True, exist_ok=True)

    def put(self, data, mime='application/octet-stream'):
        if isinstance(data, str):
            data = data.encode()
            mime = 'text/plain'
        elif not isinstance(data, bytes):
            data = canonical(data)
            mime = 'application/json'
        name = digest(data)
        file = self.blobs / name
        if not file.exists():
            with file.open('xb') as f:
                f.write(data)
        return {'sha256': name, 'bytes': len(data), 'media_type': mime, 'status': 'stored'}

    def get(self, ref):
        name = ref['sha256']
        if len(name) != 64 or any(c not in '0123456789abcdef' for c in name):
            raise ValueError('invalid content address')
        file = self.blobs / name
        if file.is_symlink() or not file.resolve().is_relative_to(self.root.resolve()):
            raise ValueError('invalid blob path')
        data = file.read_bytes()
        if len(data) != ref['bytes'] or digest(data) != name:
            raise ValueError(f'corrupt blob {name}')
        return data


def ms(start):
    return round((time.monotonic() - start) * 1000)
