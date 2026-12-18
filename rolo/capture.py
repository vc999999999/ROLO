"""Record physical requests at the forwarding boundary, independent of Pi's logs."""

from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time

from .inference import endpoint, parse_generation, split_thinking, stream_events
from .sandbox import TOOLS
from .storage import append, canonical, digest, lines, ms, write

HERE = Path(__file__).resolve().parent
SYSTEM = (
    'You are a file-processing agent. Use the available tools to complete the task. '
    'The working directory contains the input. Network is disabled. Each bash command '
    'starts a new shell. Python 3, openpyxl and headless LibreOffice are installed. '
    'Use a multiline Python script through bash for Excel files. Use this command format '
    "with real newlines decoded from JSON: python3 - <<'PY'\\n...\\nPY. "
    'Inspect the input or its provided preview, write the output and verify it. '
    'Call one tool per turn. Never repeat an unchanged command. Respond concisely.'
)
LIMITS = dict(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    max_tokens=1024,
    max_turns=6,
    timeout_ms=540000,
    truncation_mode='head_tail',
)
ROUTE = '/v1/chat/completions'


def skill_prompt(skill, system=SYSTEM):
    return system + '\n\n<skill>\n' + skill + '</skill>'


def decode_response(raw):
    content, calls, finish, usage = '', {}, None, None
    for event in stream_events(raw):
        usage = event.get('usage') or usage
        for choice in event.get('choices', []):
            delta = choice['delta']
            content += delta.get('content') or ''
            for c in delta.get('tool_calls') or []:
                item = calls.setdefault(
                    c['index'], dict(id='', type='function', function={'name': '', 'arguments': ''})
                )
                item['id'] += c.get('id') or ''
                for key in ('name', 'arguments'):
                    item['function'][key] += c.get('function', {}).get(key) or ''
            finish = choice.get('finish_reason') or finish
    if not finish:
        raise ValueError('response has no finish reason')
    message = dict(role='assistant', content=content)
    if calls:
        message['tool_calls'] = list(calls.values())
    return message, finish, usage


class Capture:
    def __init__(
        self, store, directory, box, model, skill, *,
        system=SYSTEM, tools=TOOLS, limits=None, tool_source='sandbox',
    ):
        self.store, self.path, self.box, self.model = store, directory, box, model
        self.skill = skill
        self.system = skill_prompt(skill, system) if skill else system
        self.declarations = tools
        self.tool_source = tool_source
        self.auth, self.local = secrets.token_hex(32), secrets.token_hex(32)
        self.requests, self.tools, self.visible = [], [], {}
        self.turn = 0
        self.limits = dict(LIMITS if limits is None else limits)
        if limits is None and getattr(model, 'thinking', False):
            self.limits['max_tokens'] = 2048
        self.started = time.monotonic()

    def infer(self, path, body):
        if path != ROUTE or digest(body) != self.pending_digest:
            raise ValueError('forwarded request differs')
        return self.model(body, self.turn)

    def route(self, path, body):
        if getattr(self, 'fatal', False):
            raise RuntimeError('stopped after sandbox failure')
        if ms(self.started) > self.limits['timeout_ms']:
            raise TimeoutError('attempt budget exhausted')
        if path == '/tool':
            try:
                return self.execute(json.loads(body))
            except Exception:
                self.fatal = True
                raise
        if path != ROUTE or self.turn >= self.limits['max_turns']:
            raise ValueError('unknown route or turn limit')
        self.turn += 1
        start = time.monotonic()
        self.pending_digest = digest(body)
        request = json.loads(body)
        if request['messages'][0]['content'] != self.system:
            raise ValueError('system prompt drift')
        record = dict(
            request_id=f'{self.path.name}-r{self.turn}',
            attempt_id=f'{self.path.name}-r{self.turn}-a1',
            source_id='proxy',
            source_seq=self.turn,
            request_ref=self.store.put(body, 'application/json'),
            skill_in_request=bool(self.skill and self.skill in request['messages'][0]['content']),
            started_ns=time.time_ns(),
        )
        append(self.path / 'dispatch.jsonl', record)
        for msg in request['messages']:
            if msg['role'] == 'tool':
                self.visible.setdefault(
                    msg['tool_call_id'], (self.store.put(msg['content']), record['request_id'])
                )
        conn = HTTPConnection('127.0.0.1', self.port, timeout=360)
        try:
            conn.request(
                'POST',
                ROUTE,
                body,
                {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.local},
            )
            res = conn.getresponse()
            raw = res.read()
        finally:
            conn.close()
        record.update(
            status_code=res.status, response_ref=self.store.put(raw, 'text/event-stream'), elapsed_ms=ms(start)
        )
        if res.status != 200:
            append(self.path / 'failures.jsonl', record)
            raise RuntimeError(f'inference HTTP {res.status}')
        try:
            msg, reason, usage = decode_response(raw)
        except (ValueError, KeyError, TypeError, IndexError):
            append(self.path / 'failures.jsonl', record)
            raise
        gen = self.model.generation
        if getattr(self.model, 'upstream', None):
            request_bytes, response_bytes = self.model.upstream
            record['upstream_request_ref'] = self.store.put(request_bytes, 'application/json')
            record['upstream_response_ref'] = self.store.put(response_bytes, 'text/event-stream')
        thought = None
        if 'output' in gen:
            adapter = getattr(self.model, 'adapter', None)
            thought, _ = adapter.split_thinking(gen['output']) if adapter else split_thinking(gen['output'])
            parsed = (
                adapter.parse_generation(gen['output'], self.turn, gen['finish_reason'])
                if adapter
                else parse_generation(gen['output'], self.turn, gen['finish_reason'])
            )
            record['parse_error'] = parsed[3]
        record.update(
            message=msg,
            finish_reason=reason,
            usage=usage,
            reasoning='plaintext' if thought is not None else 'absent',
            generation_ref=self.store.put(gen),
        )
        if thought is not None:
            record['reasoning_content'] = thought
        self.requests.append(record)
        append(self.path / 'requests.jsonl', record)
        print(
            f'  turn {self.turn} {reason} {(usage or {}).get("completion_tokens", "?")} tokens {record["elapsed_ms"]}ms',
            flush=True,
        )
        return raw

    def execute(self, call):
        if len(self.tools) >= self.limits.get('max_tool_calls', 16):
            raise RuntimeError('tool budget')
        parent = self.requests[-1]
        calls = {x['id']: x['function'] for x in parent['message'].get('tool_calls', [])}
        func = calls[call['call_id']]
        if (
            func['name'] != call['name']
            or json.loads(func['arguments']) != call['args']
            or any(t['call_id'] == call['call_id'] for t in self.tools)
        ):
            raise ValueError('mismatched or duplicate tool call')
        row, text = self.box.call(**call)
        row.update(
            request_id=parent['request_id'],
            attempt_id=parent['attempt_id'],
            source_id=self.tool_source,
            source_seq=len(self.tools) + 1,
        )
        append(self.path / 'executions.jsonl', row)
        self.tools.append(row)
        return canonical({'text': text, 'exit_code': row['exit_code']})

    def run(self, task):
        write(self.path / 'initial.json', self.box.initial)
        with endpoint(self.infer, self.local) as self.port, endpoint(self.route, self.auth) as port:
            cfg = dict(
                **self.limits,
                model=self.model.name,
                url=f'http://127.0.0.1:{port}',
                auth=self.auth,
                tools=self.declarations,
                prompt=task['prompt'],
                system=self.system,
            )
            # Keep Pi's source events even when the process is interrupted before agent_end.
            journal = self.path / 'pi-stream.jsonl'
            with tempfile.TemporaryDirectory() as home, journal.open('xb') as stream:
                proc = subprocess.run(
                    ['node', str(HERE / 'pi.mjs')],
                    input=canonical(cfg),
                    stdout=stream,
                    stderr=subprocess.PIPE,
                    cwd=home,
                    timeout=self.limits['timeout_ms'] / 1000 + 30,
                    env={'HOME': home, 'PATH': os.environ['PATH'], 'LANG': 'C.UTF-8'},
                )
            events = lines(journal)
            emitted = events.pop()['emitted'] if events and events[-1].get('end') else None
            for n, event in enumerate(events, 1):
                append(self.path / 'events.jsonl', dict(capture_seq=n, **event))
            for row in self.tools:
                ref, request_id = self.visible.get(row['call_id'], (None, None))
                row.update(model_visible_output_ref=ref, delivered_in=request_id)
                append(self.path / 'tools.jsonl', row)
            if proc.returncode or emitted != len(events) or not self.requests:
                error = proc.stderr.decode(errors='replace').replace(self.auth, '[redacted]')
                raise RuntimeError(f'Pi execution failed: {error[:280]}')
            if any(
                e['event'].get('message', {}).get('stopReason') in ('error', 'aborted')
                for e in events
                if e['event']['type'] == 'message_end'
            ):
                raise RuntimeError('Pi reported an inference or transport failure')
            if any(e['source_seq'] != n for n, e in enumerate(events, 1)):
                raise ValueError('source sequence gap')
            write(
                self.path / 'source.json',
                {
                    'pi': emitted,
                    'proxy': self.turn,
                    self.tool_source: len(self.tools),
                    'pi_stream_sha256': digest(journal.read_bytes()),
                },
            )
        return self.requests, self.tools
