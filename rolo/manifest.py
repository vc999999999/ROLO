"""Create and check a private bundle's file inventory and detached Ed25519 signature."""

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .checks import require
from .fetch import sha
from .storage import digest, read, write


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


def verify_signature(root, pubkey, *, schema='rolo-private-p0/1'):
    require(not pubkey.resolve().is_relative_to(root.resolve()), 'public key must be external')
    for name in ('manifest.json', 'manifest.sig'):
        require(not (root / name).is_symlink(), 'symlinked manifest')
    Ed25519PublicKey.from_public_bytes(pubkey.read_bytes()).verify(
        (root / 'manifest.sig').read_bytes(), (root / 'manifest.json').read_bytes()
    )
    manifest = read(root / 'manifest.json')
    require(
        manifest['schema'] == schema and manifest['key_id'] == digest(pubkey.read_bytes()),
        'manifest version or signing key mismatch',
    )
    entries = manifest['files']
    actual = inventory(root)
    for name in entries.keys() | actual.keys():
        require(entries.get(name) == actual.get(name), f'inventory or SHA-256 mismatch {name}')


def sign_inventory(root, pubkey, key, *, schema, batch_id, scope):
    require(not pubkey.resolve().is_relative_to(root.resolve()), 'public key must be external')
    require(not pubkey.exists() and not (root / 'manifest.sig').exists(), 'refusing to overwrite')
    public = key.public_key().public_bytes_raw()
    write(
        root / 'manifest.json',
        dict(
            schema=schema,
            files=inventory(root),
            batch_id=batch_id,
            key_id=digest(public),
            scope=scope,
        ),
    )
    with pubkey.open('xb') as f:
        f.write(public)
    with (root / 'manifest.sig').open('xb') as f:
        f.write(key.sign((root / 'manifest.json').read_bytes()))
    verify_signature(root, pubkey, schema=schema)
