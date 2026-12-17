"""No host-side command execution by the model. Only the input is mounted, read-only."""

import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from .storage import canonical, digest, ms

HERE = Path(__file__).parent
TOOL_ARGS = {
    'bash': ('Run a fresh bash shell in the working directory.', ['command']),
    'read': ('Read a UTF-8 text file. Use Python for binary data.', ['path']),
    'write': ('Write a UTF-8 text file.', ['path', 'content']),
    'edit': ('Replace one unique substring in a text file.', ['path', 'old', 'new']),
    'ls': ('List entries in a directory.', ['path']),
    'grep': ('Search a directory recursively for literal text.', ['path', 'pattern']),
}
TOOLS = [
    dict(
        name=k,
        description=d,
        parameters={
            'type': 'object',
            'properties': {a: {'type': 'string'} for a in args},
            'required': args,
            'additionalProperties': False,
        },
    )
    for k, (d, args) in TOOL_ARGS.items()
]
POLICY = [
    '--network=none',
    '--read-only',
    '--cap-drop=ALL',
    '--pids-limit=96',
    '--memory=768m',
    '--cpus=2',
    '--security-opt=no-new-privileges',
    '--user=10001:10001',
    '--ulimit',
    'fsize=16777216:16777216',
    '--workdir=/state/work',
]
for name in ('work', 'home', 'tmp'):
    POLICY += ['--tmpfs', f'/state/{name}:rw,nosuid,nodev,size=48m,uid=10001,gid=10001,mode=700']


def docker(*args, stdin=None, timeout=45):
    r = subprocess.run(['docker', *args], input=stdin, capture_output=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(
            f'Docker {args[0]} failed ({r.returncode}): {r.stderr.decode(errors="replace")[:400]}'
        )
    return r.stdout


def image_id():
    return (
        docker('image', 'inspect', os.environ.get('ROLO_IMAGE', 'rolo-p0:1'), '--format', '{{.Id}}')
        .decode()
        .strip()
    )


def grade_many(image, task, frozen, outputs):
    code = (HERE / 'grade.py').read_text()

    def b64(data):
        return base64.b64encode(data).decode()

    payloads = [canonical(dict(task=task, input=b64(frozen), submission=b64(x))) for x in outputs]
    try:
        raw = docker(
            'run',
            '--rm',
            '-i',
            *POLICY,
            image,
            'timeout',
            '180',
            'python3',
            '-I',
            '-B',
            '-c',
            code,
            stdin=b'\n'.join(payloads) + b'\n',
            timeout=195,
        )
        results = [json.loads(line) for line in raw.splitlines()]
        if len(results) != len(outputs) or any(r['verdict'] == 'pass' and not r['checks'] for r in results):
            raise ValueError('missing grading results')
        return results
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return [dict(verdict='ungraded', reason=str(exc)[:300], checks=[]) for _ in outputs]


SNAPSHOT = """
import base64, json, stat
from pathlib import Path
tree = {}
base = Path('/state')
size = 0
for p in sorted(base.rglob('*')):
    s = p.lstat()
    item = {'mode': stat.S_IMODE(s.st_mode)}
    if stat.S_ISREG(s.st_mode):
        size += s.st_size
        if size > 12000000:
            raise RuntimeError('snapshot size limit')
        item['data'] = base64.b64encode(p.read_bytes()).decode()
    elif stat.S_ISSOCK(s.st_mode) and p.parent == base / 'tmp' and p.name.startswith('OSL_PIPE_SingleOfficeIPC_'):
        # Calc may leave an inert IPC socket after exiting. Never follow or open it.
        item.update(kind='libreoffice_ipc_socket', recoverable=False)
    elif not stat.S_ISDIR(s.st_mode):
        raise ValueError('non-regular file in writable layer')
    tree[str(p.relative_to(base))] = item
print(json.dumps(tree))
"""

FILE_TOOL = """
from pathlib import Path
import json, sys
name, args = json.load(sys.stdin)
p = Path(args['path']).resolve()
if not p.is_relative_to('/state'):
    raise ValueError('outside working tree')
if name == 'read':
    print(p.read_text(), end='')
elif name == 'ls':
    print(*sorted(x.name for x in p.iterdir()), sep='\\n')
elif name == 'write':
    print(p.write_text(args['content']), 'characters written')
elif name == 'edit':
    before = p.read_text()
    if not args['old'] or before.count(args['old']) != 1:
        raise ValueError('match must be unique')
    p.write_text(before.replace(args['old'],args['new']))
    print('edited')
"""


class Box:
    def __init__(self, image, frozen, store):
        self.name = 'rolo-' + uuid.uuid4().hex
        self.image, self.frozen, self.store = image, frozen, store

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='rolo-')
        path = Path(self.tmp.name) / 'input.xlsx'
        path.write_bytes(self.frozen)
        path.chmod(0o444)
        os.utime(path, (946684800, 946684800))
        try:
            docker(
                'run',
                '--rm',
                '-d',
                '--name',
                self.name,
                *POLICY,
                '--mount',
                f'type=bind,src={path},dst=/state/work/input.xlsx,readonly',
                self.image,
                'sleep',
                '1000',
            )
            self.initial = self.snapshot()
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        try:
            docker('rm', '-f', self.name)
        finally:
            self.tmp.cleanup()

    def snapshot_files(self):
        tree = json.loads(docker('exec', self.name, 'python3', '-I', '-B', '-c', SNAPSHOT))
        for entry in tree.values():
            if 'data' in entry:
                entry['ref'] = self.store.put(base64.b64decode(entry.pop('data')))
        return tree

    def snapshot(self):
        tree = self.snapshot_files()
        if tree['work/input.xlsx']['ref']['sha256'] != digest(self.frozen):
            raise ValueError('input changed')
        return self.store.put(tree)

    def output(self, snap):
        item = json.loads(self.store.get(snap)).get('work/fixed.xlsx', {})
        return self.store.get(item['ref']) if 'ref' in item else b''

    def call(self, call_id, name, args):
        if (
            name not in TOOL_ARGS
            or set(args) != set(TOOL_ARGS[name][1])
            or not all(isinstance(v, str) for v in args.values())
        ):
            raise ValueError('unknown tool or invalid arguments')
        start = time.monotonic()
        before = self.snapshot()
        stdin = None
        if name == 'bash':
            command = ['bash', '--noprofile', '--norc', '-c', args['command']]
        elif name == 'grep':
            command = ['grep', '-rnF', '--', args['pattern'], args['path']]
        else:
            command = ['python3', '-I', '-B', '-c', FILE_TOOL]
            stdin = canonical([name, args])
        # Only execute inside the isolated, non-root sandbox. Limit host output even on floods.
        argv = ['docker', 'exec', '-i', self.name, 'timeout', '-k', '1', '25', *command]
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            p = subprocess.run(argv, input=stdin or b'', stdout=stdout, stderr=stderr, timeout=35)
            if stdout.tell() + stderr.tell() > 8_000_000:
                raise RuntimeError('output budget exceeded')
            stdout.seek(0)
            stderr.seek(0)
            out, err = stdout.read(), stderr.read()
        after = self.snapshot()
        raw = {'stdout': self.store.put(out), 'stderr': self.store.put(err)}
        text = (out + err).decode(errors='replace')
        clipped = len(text) > 6000
        visible = ('[truncated to last 6000 chars]\n' if clipped else '') + text[-6000:]
        visible += f'\n[exit {p.returncode}]'
        record = dict(
            call_id=call_id,
            name=name,
            args=args,
            exit_code=p.returncode,
            raw_output_ref=self.store.put(raw),
            tool_result_ref=self.store.put(visible),
            truncated=clipped,
            before=before,
            after=after,
            elapsed_ms=ms(start),
        )
        return record, visible
