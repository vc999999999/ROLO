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
MAX_OUTPUT_CHARS = 6000
HEAD_OUTPUT_CHARS = 2000
TAIL_OUTPUT_CHARS = 4000
TRUNCATION_MODES = ('tail', 'head_tail')


def format_tool_output(text, exit_code, mode='tail'):
    if mode not in TRUNCATION_MODES:
        raise ValueError(f'unknown truncation mode: {mode}')
    clipped = len(text) > MAX_OUTPUT_CHARS
    if not clipped:
        visible = text
    elif mode == 'tail':
        visible = '[truncated to last 6000 chars]\n' + text[-MAX_OUTPUT_CHARS:]
    else:
        omitted = len(text) - HEAD_OUTPUT_CHARS - TAIL_OUTPUT_CHARS
        visible = (
            text[:HEAD_OUTPUT_CHARS]
            + f'\n[... truncated {omitted} chars ...]\n'
            + text[-TAIL_OUTPUT_CHARS:]
        )
    return visible + f'\n[exit {exit_code}]', clipped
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
import base64, hashlib, json, stat, sys
from pathlib import Path
raw_stdin = sys.stdin.read()
known = set(json.loads(raw_stdin)) if raw_stdin else set()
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
        raw = p.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        if h in known:
            item['sha256'] = h
        else:
            item['data'] = base64.b64encode(raw).decode()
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
    def __init__(self, image, frozen, store, *, strict_snapshots=False, truncation_mode='tail'):
        if truncation_mode not in TRUNCATION_MODES:
            raise ValueError(f'unknown truncation mode: {truncation_mode}')
        self.name = 'rolo-' + uuid.uuid4().hex
        self.image, self.frozen, self.store = image, frozen, store
        self.strict_snapshots = strict_snapshots
        self.truncation_mode = truncation_mode
        self._known_blobs = {}
        self._last_snap = None

    def _remember_blob(self, data):
        ref = self.store.put(data)
        self._known_blobs[ref['sha256']] = ref
        return ref

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='rolo-')
        path = Path(self.tmp.name) / 'input.xlsx'
        path.write_bytes(self.frozen)
        path.chmod(0o444)
        os.utime(path, (946684800, 946684800))
        self._remember_blob(self.frozen)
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
        tree = json.loads(
            docker(
                'exec',
                '-i',
                self.name,
                'python3',
                '-I',
                '-B',
                '-c',
                SNAPSHOT,
                stdin=canonical(sorted(self._known_blobs)),
            )
        )
        for entry in tree.values():
            if 'data' in entry:
                entry['ref'] = self._remember_blob(base64.b64decode(entry.pop('data')))
            elif 'sha256' in entry:
                h = entry.pop('sha256')
                if h not in self._known_blobs:
                    raise ValueError('unknown snapshot blob hash')
                entry['ref'] = self._known_blobs[h]
        return tree

    def snapshot(self):
        tree = self.snapshot_files()
        if tree['work/input.xlsx']['ref']['sha256'] != digest(self.frozen):
            raise ValueError('input changed')
        snap = self.store.put(tree)
        self._last_snap = snap
        return snap

    def _before_snapshot(self):
        if not self.strict_snapshots and self._last_snap is not None:
            return self._last_snap
        return self.snapshot()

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
        before = self._before_snapshot()
        self._last_snap = None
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
        visible, clipped = format_tool_output(text, p.returncode, self.truncation_mode)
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
