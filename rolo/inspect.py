"""Look up a captured decision, or restore its files. Never execute recorded commands."""

import argparse
import json
from pathlib import Path
import stat

from .checks import checked_tree, require
from .manifest import verify_signature
from .storage import Evidence, lines, read


def restore(store, tree_ref, out):
    tree = checked_tree(store, tree_ref)
    files = []
    for name, entry in tree.items():
        require(entry.get('recoverable', True), 'snapshot contains a non-restorable IPC endpoint')
        files.append((out / name, store.get(entry['ref']) if 'ref' in entry else None, entry['mode']))
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for path, data, mode in files:
        if data is None:
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
            # Extract for inspection. Do not create executable or setuid files.
            path.chmod(mode & (stat.S_IRUSR | stat.S_IWUSR))


def show(root, job_id, turn=None, out=None, step=None):
    store = Evidence(root)
    traces = lines(root / 'traces.jsonl')
    decisions = {r['trace_id']: r for r in lines(root / 'quality/decisions.jsonl')}
    for trace in traces:
        tid = trace['trace_id']
        seal = read(root / 'evidence/runs' / tid / 'seal.json')
        trace.update(
            coverage=seal['coverage'],
            replay_status=decisions[tid]['replay_status'],
            sample_id=decisions[tid].get('sample_id'),
        )
    if job_id is None:
        return [
            {
                k: t[k]
                for k in (
                    'job_id',
                    'task_id',
                    'arm',
                    'trace_id',
                    'execution',
                    'verdict',
                    'requests',
                    'tools',
                    'coverage',
                    'replay_status',
                    'sample_id',
                )
            }
            for t in traces
        ]
    matches = [t for t in traces if t['job_id'] == job_id]
    require(len(matches) == 1, 'unknown job ID')
    trace = matches[0]
    folder = root / 'evidence/runs' / trace['trace_id']
    if out:
        require(step is not None and 0 <= step <= trace['tools'], 'step out of bounds')
        tree = read(folder / 'initial.json') if step == 0 else lines(folder / 'tools.jsonl')[step - 1]['after']
        restore(store, tree, out)
    if turn is None:
        return trace
    require(1 <= turn <= trace['requests'], 'turn out of bounds')
    req = lines(folder / 'requests.jsonl')[turn - 1]
    steps = lines(folder / 'tools.jsonl') if trace['tools'] else []
    results = []
    for tool in steps:
        if tool['request_id'] == req['request_id']:
            raw = json.loads(store.get(tool['raw_output_ref']))
            visible = tool['model_visible_output_ref']
            results.append(
                dict(
                    call_id=tool['call_id'],
                    exit_code=tool['exit_code'],
                    stdout=store.get(raw['stdout']).decode(errors='replace'),
                    stderr=store.get(raw['stderr']).decode(errors='replace'),
                    tool_result=store.get(tool['tool_result_ref']).decode(),
                    model_visible=store.get(visible).decode() if visible else None,
                    delivered_in=tool['delivered_in'],
                )
            )
    return dict(
        trace=trace,
        request_id=req['request_id'],
        request=json.loads(store.get(req['request_ref'])),
        response=req['message'],
        usage=req['usage'],
        results=results,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--key', type=Path, required=True)
    parser.add_argument('--job')
    parser.add_argument('--turn', type=int, help='1-based model request')
    parser.add_argument('--restore', type=Path, help='new directory, requires --job and --step')
    parser.add_argument('--step', type=int, help='0 = initial state, k = after tool k')
    args = parser.parse_args(argv)
    if (args.step is None) != (args.restore is None):
        parser.error('--step and --restore must be supplied together')
    if not args.job and (args.turn is not None or args.restore):
        parser.error('--turn and --restore require --job')
    verify_signature(args.batch, args.key)
    print(
        json.dumps(show(args.batch, args.job, args.turn, args.restore, args.step), ensure_ascii=False, indent=2)
    )


if __name__ == '__main__':
    main()
