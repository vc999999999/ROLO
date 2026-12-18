"""Generate the sample trajectories in examples/trajectories/ with the real demo executor.

Usage (from the repository root, after `pip install -e .`):

    .venv/bin/python examples/generate.py            # refuses to overwrite
    .venv/bin/python examples/generate.py --force    # regenerate examples/trajectories/

Every trajectory is produced by rolo.demo.run_session (the same pure-Python session
executor used by `python -m rolo.demo`) with the deterministic ScriptedModel, and is
graded by the real hard checks (rolo.checks.check_session via rolo.retention.tasks.
inspect_case). No Docker, no model weights, no Node, no network. All documents and
answers below are original fictional data written for this repository (CC0, see
examples/README.md). The full evidence layout (requests.jsonl / tools.jsonl /
events.jsonl / blobs) is written to a temporary directory; each trajectory.json here
is a human-readable extract of that evidence, including the exact per-turn model
input messages and the sandbox receipts.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rolo.demo import ScriptedModel, run_session
from rolo.retention.kv import Snapshots
from rolo.retention.tasks import READ
from rolo.retention.trial import settings
from rolo.storage import lines


# ---- extractors: the scripted model answers only from receipts it can see ----

def field(key):
    def extract(seen):
        for text in seen:
            for line in text.splitlines():
                if line.startswith(key + ' = '):
                    return line.split('=', 1)[1].strip()
        return 'unknown'
    return extract


def json_field(key):
    def extract(seen):
        match = re.search(r'"' + key + r'":\s*"([^"]+)"', '\n'.join(seen))
        return match.group(1) if match else 'unknown'
    return extract


def csv_sum(column, first_row_only=False):
    def extract(seen):
        rows = [line.split(',') for text in seen for line in text.splitlines()[1:] if ',' in line]
        if not rows:
            return 'unknown'
        if first_row_only:  # scripted slip: stops after the first data row
            return rows[0][column]
        return str(sum(int(row[column]) for row in rows))
    return extract


def cfg_diff_value(seen):
    def parse(text):
        return dict(line.split(' = ', 1) for line in text.splitlines() if ' = ' in line)
    if len(seen) < 2:
        return 'unknown'
    a, b = parse(seen[0]), parse(seen[1])
    for key in a:
        if a[key] != b.get(key):
            return b.get(key, 'unknown')
    return 'unknown'


def product(key_a, key_b):
    def extract(seen):
        values = {}
        for text in seen:
            for line in text.splitlines():
                for key in (key_a, key_b):
                    if line.startswith(key + ' = '):
                        values[key] = int(line.split('=', 1)[1].strip())
        if len(values) != 2:
            return 'unknown'
        return str(values[key_a] * values[key_b])
    return extract


def owner_of(service):
    def extract(seen):
        for text in seen:
            try:
                data = json.loads(text)
            except ValueError:
                continue
            if isinstance(data, dict) and service in data.get('owners', {}):
                return data['owners'][service]
        return 'unknown'
    return extract


def max_quota_region(seen):
    best, best_quota = 'unknown', -1
    for text in seen:
        values = dict(line.split(' = ', 1) for line in text.splitlines() if ' = ' in line)
        if 'region' in values and 'quota' in values and int(values['quota']) > best_quota:
            best, best_quota = values['region'], int(values['quota'])
    return best


def over_limit(seen):
    values = {}
    for text in seen:
        for line in text.splitlines():
            for key in ('limit', 'used'):
                if line.startswith(key + ' = '):
                    values[key] = int(line.split('=', 1)[1].strip())
    if len(values) != 2:
        return 'unknown'
    return 'yes' if values['used'] > values['limit'] else 'no'


# ---- 14 original fictional tasks: 2-4 turns, varied tool sequences, 11 pass / 3 fail ----

def cases():
    return [
        dict(
            task_id='t01-service-version', turns=2,
            summary='读一份服务配置回答版本号（2 轮，成功）。',
            documents={'service.cfg': 'name = cedar-cache\nversion = 2.4.1\nport = 7480\n'},
            answer='2.4.1', reads=['service.cfg'], extract=field('version'),
            prompt='Use the read tool to inspect service.cfg. Which version is configured? '
            'Reply only with the version number.',
        ),
        dict(
            task_id='t02-license-lookup', turns=2,
            summary='读 package.json 查 license 字段（2 轮，成功）。',
            documents={'package.json': '{"name": "drift-broker", "license": "Apache-2.0", "private": true}\n'},
            answer='Apache-2.0', reads=['package.json'], extract=json_field('license'),
            prompt='Use the read tool to inspect package.json. Which license does it declare? '
            'Reply only with the license identifier.',
        ),
        dict(
            task_id='t03-order-total', turns=2,
            summary='读订单 CSV 并对数量列求和（2 轮，成功）。',
            documents={'orders.csv': 'sku,qty\nA-11,4\nB-22,7\nC-33,9\n'},
            answer='20', reads=['orders.csv'], extract=csv_sum(1),
            prompt='Use the read tool to inspect orders.csv. What is the total of the qty column? '
            'Reply only with the number.',
        ),
        dict(
            task_id='t04-deploy-port', turns=3,
            summary='先读部署配置再读路由表，回答监听端口（3 轮，成功）。',
            documents={
                'deploy.cfg': 'service = ember-queue\nport = 9310\nreplicas = 2\n',
                'routes.cfg': 'route = /ingest -> ember-queue\nroute = /status -> ember-queue\n',
            },
            answer='9310', reads=['deploy.cfg', 'routes.cfg'], extract=field('port'),
            prompt='Use the read tool to inspect deploy.cfg first and routes.cfg second, one per turn. '
            'Which port does ember-queue listen on? Reply only with the port number.',
        ),
        dict(
            task_id='t05-config-diff', turns=3,
            summary='对比两个节点配置，找出唯一差异项在 node-b 的取值（3 轮，成功）。',
            documents={
                'node-a.cfg': 'mode = active\ncache_ttl = 256\nworkers = 4\n',
                'node-b.cfg': 'mode = active\ncache_ttl = 512\nworkers = 4\n',
            },
            answer='512', reads=['node-a.cfg', 'node-b.cfg'], extract=cfg_diff_value,
            prompt='Use the read tool to inspect node-a.cfg first and node-b.cfg second, one per turn. '
            'Exactly one setting differs. What is its value in node-b.cfg? Reply only with that value.',
        ),
        dict(
            task_id='t06-retry-budget', turns=3,
            summary='读两份配置并计算 max_retries × retry_window_seconds（3 轮，成功）。',
            documents={
                'policy.cfg': 'max_retries = 4\njitter = on\n',
                'timing.cfg': 'retry_window_seconds = 15\nheartbeat_seconds = 5\n',
            },
            answer='60', reads=['policy.cfg', 'timing.cfg'],
            extract=product('max_retries', 'retry_window_seconds'),
            prompt='Use the read tool to inspect policy.cfg first and timing.cfg second, one per turn. '
            'What is max_retries multiplied by retry_window_seconds? Reply only with the number.',
        ),
        dict(
            task_id='t07-service-owner', turns=2,
            summary='读 owners.json 查某个服务的负责团队（2 轮，成功）。',
            documents={'owners.json': '{"team": "platform", "owners": {"beacon-relay": "north-platform", '
            '"cedar-cache": "storage guild"}}\n'},
            answer='north-platform', reads=['owners.json'], extract=owner_of('beacon-relay'),
            prompt='Use the read tool to inspect owners.json. Which team owns beacon-relay? '
            'Reply only with the team name.',
        ),
        dict(
            task_id='t08-missing-plan', turns=3,
            summary='第一次 read 命中不存在的文档（exit 1），改读备用文档后答对（3 轮，成功，含失败工具调用）。',
            documents={'fallback.txt': 'launch_window = 2026-07-14\ncontact = release-crew\n'},
            answer='2026-07-14', reads=['plan.txt', 'fallback.txt'], extract=field('launch_window'),
            prompt='Use the read tool to try plan.txt first; if it is unavailable, read fallback.txt '
            'on the next turn. What is the launch_window date? Reply only with the date.',
        ),
        dict(
            task_id='t09-region-quota', turns=4,
            summary='读三个区域配置，回答配额最大的区域名（4 轮，成功）。',
            documents={
                'west.cfg': 'region = west-1\nquota = 120\n',
                'east.cfg': 'region = east-2\nquota = 340\n',
                'south.cfg': 'region = south-3\nquota = 210\n',
            },
            answer='east-2', reads=['west.cfg', 'east.cfg', 'south.cfg'], extract=max_quota_region,
            prompt='Use the read tool to inspect west.cfg, then east.cfg, then south.cfg, one per turn. '
            'Which region has the largest quota? Reply only with the region name.',
        ),
        dict(
            task_id='t10-threshold-check', turns=3,
            summary='读上限配置与用量日志，判断是否超限（3 轮，成功）。',
            documents={
                'limits.cfg': 'metric = open_sessions\nlimit = 500\n',
                'usage.log': 'metric = open_sessions\nused = 612\nsampled_at = 2026-06-30T09:00\n',
            },
            answer='yes', reads=['limits.cfg', 'usage.log'], extract=over_limit,
            prompt='Use the read tool to inspect limits.cfg first and usage.log second, one per turn. '
            'Does the used value exceed the limit? Reply only with yes or no.',
        ),
        dict(
            task_id='t11-build-status', turns=2,
            summary='读构建日志回答构建状态（2 轮，成功）。',
            documents={'build.log': 'build = 4821\nstatus = green\nduration_seconds = 214\n'},
            answer='green', reads=['build.log'], extract=field('status'),
            prompt='Use the read tool to inspect build.log. What is the build status? '
            'Reply only with the status word.',
        ),
        dict(
            task_id='t12-stale-version', turns=2,
            summary='scripted 模型读错文档：读了归档配置而不是 current.cfg，答了过期版本（2 轮，失败）。',
            documents={
                'current.cfg': 'name = harbor-sync\nversion = 2.0.1\n',
                'archive.cfg': 'name = harbor-sync\nversion = 1.2.0\nretired = true\n',
            },
            answer='2.0.1', reads=['archive.cfg'], extract=field('version'),
            prompt='Use the read tool to inspect current.cfg. Which version is configured there? '
            'Reply only with the version number.',
        ),
        dict(
            task_id='t13-license-not-found', turns=3,
            summary='只读了 readme 和 notes，两份都没有 license 字段，答 unknown（3 轮，失败）。',
            documents={
                'readme.txt': 'falcon-index\nsee docs for setup\nchannel: #falcon\n',
                'notes.txt': 'note = nightly build\nstatus = green\n',
                'license.json': '{"name": "falcon-index", "license": "BSD-3-Clause"}\n',
            },
            answer='BSD-3-Clause', reads=['readme.txt', 'notes.txt'], extract=json_field('license'),
            prompt='Use the read tool to inspect readme.txt first and notes.txt second, one per turn. '
            'Which license does the project declare? Reply only with the license identifier.',
        ),
        dict(
            task_id='t14-sum-slip', turns=2,
            summary='scripted 求和只算了第一行就停（模拟计算失误），总数答错（2 轮，失败）。',
            documents={'inventory.csv': 'bin,count\nnorth,3\nsouth,5\nwest,8\n'},
            answer='16', reads=['inventory.csv'], extract=csv_sum(1, first_row_only=True),
            prompt='Use the read tool to inspect inventory.csv. What is the total of the count column? '
            'Reply only with the number.',
        ),
    ]


def trajectory(case, run, folder):
    """Human-readable extract of the real evidence written by run_session."""
    receipts = {row['call_id']: row for row in lines(folder / 'tools.jsonl')}
    turns = []
    for turn, request in enumerate(run.requests, 1):
        body = json.loads(run.store.get(request['request_ref']))
        calls = request['message'].get('tool_calls', [])
        turns.append(dict(
            turn=turn,
            model_input_messages=body['messages'],
            model_output=request['message']['content'],
            tool_calls=[
                dict(call_id=c['id'], name=c['function']['name'],
                     arguments=json.loads(c['function']['arguments']))
                for c in calls
            ],
            tool_receipts=[
                dict(call_id=c['id'], exit_code=receipts[c['id']]['exit_code'],
                     output=run.store.get(receipts[c['id']]['tool_result_ref']).decode())
                for c in calls
            ],
            finish_reason=request['finish_reason'],
        ))
    return dict(
        schema='rolo-example-trajectory/1',
        generator='examples/generate.py via rolo.demo.run_session + rolo.checks hard checks',
        task=dict(
            task_id=case['task_id'], summary=case['summary'], prompt=case['prompt'],
            expected_answer=case['answer'], documents=case['documents'],
        ),
        session=dict(
            model=ScriptedModel.name,
            system_prompt=json.loads((folder / 'context.json').read_bytes())['system'],
            tools=[READ],
            limits=json.loads((folder / 'context.json').read_bytes())['limits'],
            turns=turns,
            final_answer=run.requests[-1]['message']['content'],
        ),
        hard_checks=run.checks,
        passed=run.passed,
        counts=dict(turns=len(run.requests), tool_calls=len(run.calls)),
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'trajectories')
    cli.add_argument('--force', action='store_true', help='replace an existing trajectories directory')
    args = cli.parse_args(argv)
    out = args.out
    if out.exists():
        if not args.force:
            raise SystemExit(f'refusing to overwrite {out} (use --force)')
        shutil.rmtree(out)
    out.mkdir(parents=True)
    index = []
    with TemporaryDirectory(prefix='rolo-examples-') as tmp:
        root = Path(tmp)
        snapshots = Snapshots(root, 'off', 0)
        for n, case in enumerate(cases()):
            task = {k: case[k] for k in ('task_id', 'documents', 'answer', 'prompt')}
            cfg = settings(dict(id=ScriptedModel.name), 1000 + 17 * n, False,
                           case['turns'], 8192, 'off', 0, None)
            model = ScriptedModel(cfg['session_seed'])
            model.policy = dict(reads=case['reads'], extract=case['extract'])
            run, trace = run_session(root, task, model, cfg['limits'], None, None, None,
                                     snapshots, 'source')
            folder = root / 'evidence' / 'runs' / (task['task_id'] + '.source')
            data = trajectory(case, run, folder)
            assert data['counts']['turns'] == case['turns'], case['task_id']
            assert data['passed'] == (case['task_id'] not in
                                      ('t12-stale-version', 't13-license-not-found', 't14-sum-slip'))
            (out / case['task_id']).mkdir()
            with (out / case['task_id'] / 'trajectory.json').open('x', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write('\n')
            index.append(dict(
                task_id=case['task_id'], summary=case['summary'], turns=data['counts']['turns'],
                tool_calls=data['counts']['tool_calls'], passed=data['passed'],
                final_answer=data['session']['final_answer'], expected_answer=case['answer'],
            ))
            print(f"{case['task_id']:<22} turns={data['counts']['turns']} "
                  f"tools={data['counts']['tool_calls']} passed={data['passed']}")
    with (out / 'index.json').open('x', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(f'wrote {len(index)} trajectories to {out}')


if __name__ == '__main__':
    main()