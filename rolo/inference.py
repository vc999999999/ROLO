"""Local MLX and remote teachers behind a loopback SSE proxy."""

from contextlib import contextmanager
import gc
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .fetch import sha
from .responses import completed, request_body, to_sse
from .storage import canonical


def decode_calls(text, turn):
    parts = re.split(r'(<tool_call>.*?</tool_call>)', text, flags=re.S)
    content, calls = [], []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if '<tool_call>' in part or '</tool_call>' in part:
                raise ValueError('unclosed tool call')
            content.append(part)
        else:
            obj = json.loads(part[len('<tool_call>') : -len('</tool_call>')])
            if not isinstance(obj['name'], str) or not isinstance(obj['arguments'], dict):
                raise ValueError('invalid tool call')
            calls.append(
                {
                    'index': len(calls),
                    'id': f'call_{turn}_{len(calls)}',
                    'type': 'function',
                    'function': {'name': obj['name'], 'arguments': canonical(obj['arguments']).decode()},
                }
            )
    return ''.join(content).strip(), calls


def split_thinking(text):
    m = re.match(r'^\s*<think>(.*?)</think>\s*(.*)$', text, flags=re.S)
    if m:
        return m.group(1), m.group(2)
    return None, text


def parse_generation(text, turn, reason):
    """Keep malformed tool output as evidence. Never dispatch part of a call."""
    _, body = split_thinking(text)
    if '<think>' in body or '</think>' in body:
        return body, [], reason, 'unclosed_thinking'
    try:
        content, calls = decode_calls(body, turn) if reason == 'stop' else (body, [])
    except (ValueError, KeyError, TypeError) as exc:
        return body, [], reason, f'invalid_tool_call: {exc}'
    return content, calls, 'tool_calls' if calls else reason, None


def sse(model, turn, text, usage, reason):
    content, calls, reason, _ = parse_generation(text, turn, reason)

    def frame(delta, finish=None):
        return (
            b'data: '
            + canonical(
                dict(
                    id=f'chatcmpl-{turn}',
                    model=model,
                    created=int(time.time()),
                    object='chat.completion.chunk',
                    choices=[dict(index=0, delta=delta, finish_reason=finish)],
                    usage=usage if finish else None,
                )
            )
            + b'\n\n'
        )

    parts = [frame({'role': 'assistant', 'content': content})]
    parts.extend(frame({'tool_calls': [call]}) for call in calls)
    parts.append(frame({}, reason))
    return b''.join(parts) + b'data: [DONE]\n\n'


def render_request(tokenizer, req, thinking=False):
    # Pi sends OpenAI wire format. Qwen expects a string and structured arguments.
    # Normalize a new copy, keeping the physical request untouched.
    messages = []
    for raw in req['messages']:
        msg = {**raw, 'content': raw.get('content') or ''}
        if 'tool_calls' in raw:
            msg['tool_calls'] = []
            for c in raw['tool_calls']:
                fn = c['function']
                args = fn['arguments']
                parsed = json.loads(args) if isinstance(args, str) else args
                msg['tool_calls'].append({**c, 'function': {**fn, 'arguments': parsed}})
        messages.append(msg)
    return tokenizer.apply_chat_template(
        messages, tools=req['tools'], add_generation_prompt=True, tokenize=False, enable_thinking=thinking
    )


class LocalModel:
    def __init__(self, spec, directory, thinking=False, *, session_seed=None, context_limit=8192):
        from mlx_lm import load

        self.name = spec['id']
        self.thinking = thinking
        self.session_seed = session_seed
        self.context_limit = context_limit
        for name, checksum in spec['sha256'].items():
            if sha(Path(directory) / name) != checksum:
                raise ValueError(f'model hash mismatch {name}')
        self.model, self.tokenizer = load(str(Path(directory).resolve()))
        self.reset_cache()
        self.attempt_index = -1

    def reset_cache(self):
        """Start an independent continuation, even if its first live request is turn N."""
        self.generation = None
        self.previous = []
        self.cache = None

    def __call__(self, body, turn):
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        req = json.loads(body)
        if req['model'] != self.name or not req['stream']:
            raise ValueError('unexpected deployment')
        rendered = render_request(self.tokenizer, req, thinking=self.thinking)
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        limit = req['max_tokens']
        if len(ids) + limit > self.context_limit:
            raise ValueError('context budget')
        if turn == 1:
            self.attempt_index += 1
        base = self.session_seed if self.session_seed is not None else 1729 + self.attempt_index * 100
        seed = base + turn - 1
        mx.random.seed(seed)
        # Reuse only an exact prefix within a single attempt. The chat template
        # can change earlier assistant text, so matching by turn count is unsafe.
        cached = 0
        if turn > 1 and self.cache is not None:
            for old, new in zip(self.previous, ids[:-1]):
                if old != new:
                    break
                cached += 1
            remove = self.cache[0].offset - cached
            if remove < 0 or trim_prompt_cache(self.cache, remove) != remove:
                cached = 0
        if not cached:
            self.cache = None
            gc.collect()
            clear_fn = getattr(mx, 'clear_cache', None) or getattr(mx.metal, 'clear_cache', None)
            if clear_fn:
                clear_fn()
            self.cache = make_prompt_cache(self.model)
        pieces, tokens, logprobs, last = [], [], [], None
        for last in stream_generate(
            self.model,
            self.tokenizer,
            prompt=ids[cached:],
            max_tokens=limit,
            prompt_cache=self.cache,
            sampler=make_sampler(temp=req['temperature'], top_p=req['top_p'], top_k=req['top_k']),
        ):
            pieces.append(last.text)
            tokens.append(int(last.token))
            logprobs.append(float(last.logprobs[last.token].item()))
        if last is None:
            raise RuntimeError('empty generation stream')
        text = ''.join(pieces)
        self.previous = ids
        usage = dict(
            prompt_tokens=len(ids),
            completion_tokens=last.generation_tokens,
            total_tokens=len(ids) + last.generation_tokens,
            prompt_tokens_details={'cached_tokens': cached},
        )
        self.generation = dict(
            input_ids=ids,
            token_ids=tokens,
            logprobs=logprobs,
            seed=seed,
            output=text,
            usage=usage,
            finish_reason=last.finish_reason,
            peak_gb=last.peak_memory,
            generation_tps=last.generation_tps,
        )
        return sse(self.name, turn, text, usage, last.finish_reason)


def stream_events(raw):
    """Read the OpenAI-compatible SSE records, including usage-only chunks."""
    frames = [s[5:].strip() for s in raw.splitlines() if s.startswith(b'data:')]
    if not frames or frames.pop() != b'[DONE]':
        raise ValueError('incomplete SSE')
    for data in frames:
        event = json.loads(data)
        if 'error' in event:
            raise ValueError('remote stream returned an error')
        yield event


def reported_model(raw):
    names = {e['model'] for e in stream_events(raw) if e.get('model')}
    if len(names) > 1:
        raise ValueError('model changed within a response')
    return next(iter(names), None)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class RemoteModel:
    """Use an explicit remote protocol. The Pi side always speaks chat-completion SSE."""

    def __init__(self, model_id, base_url, api_key=None, timeout=360, *, expected_model=None,
                 protocol='chat-completions-sse'):
        self.name = model_id
        self.expected_model = expected_model
        url = urlsplit(base_url)
        if (not url.hostname or url.username is not None or url.query or url.fragment
                or url.scheme not in ('http', 'https')):
            raise ValueError('provide a base URL without credentials, query or fragment')
        if url.scheme == 'http' and url.hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise ValueError('use HTTPS or a local loopback tunnel for remote inference')
        self.url = base_url.rstrip('/')
        self.protocol = protocol
        suffix = {'responses': '/responses', 'chat-completions-sse': '/chat/completions'}[protocol]
        if not self.url.endswith(suffix):
            if self.url.endswith(('/responses', '/chat/completions')):
                raise ValueError('endpoint path does not match protocol')
            self.url += ('' if self.url.endswith('/v1') else '/v1') + suffix
        self.history = []
        self.upstream = None
        self.opener = build_opener(_NoRedirect)
        self.api_key = api_key
        self.timeout = timeout
        self.generation = None

    def __call__(self, body, turn):
        req_obj = json.loads(body)
        if req_obj['model'] != self.name or not req_obj.get('stream'):
            raise ValueError('unexpected deployment')
        if turn == 1:
            self.history = []
        self.upstream = None
        if self.protocol == 'responses':
            native = request_body(req_obj, self.history)
            body = canonical(native)
        headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream', 'Accept-Encoding': 'identity'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        request = Request(self.url, data=body, headers=headers, method='POST')
        try:
            with self.opener.open(request, timeout=self.timeout) as resp:
                # A complete SSE terminal event is required before acting on the model's output.
                raw = b''.join(resp)
        except HTTPError as exc:
            # Never forward an error body, even on a private run. Report only known categories.
            data = exc.read(65536).lower()
            tags = ('unsupported_parameter', 'unsupported_value', 'invalid_request_error', 'invalid_api_key',
                    'model_not_found', 'insufficient_quota', 'rate_limit_exceeded', 'permission_denied',
                    'billing_hard_limit_reached', 'context_length_exceeded', 'organization must be verified',
                    'codex', 'responses api', 'chat completions', 'max_output_tokens', 'reasoning.effort',
                    'parallel_tool_calls', 'invalid_function_parameters', 'service_tier', 'store')
            label = ', '.join(t for t in tags if t.encode() in data)
            raise RuntimeError(f'remote inference HTTP {exc.code} {label}'.rstrip()) from None
        if self.api_key and self.api_key.encode() in raw:
            raise ValueError('credential echoed by remote inference')
        if self.protocol == 'responses':
            response = completed(raw)
            self.upstream = (body, raw)
            raw = to_sse(response, turn)
            self.history = [*native['input'], *response['output']]
        served = reported_model(raw)
        if self.expected_model and served != self.expected_model:
            raise ValueError('unexpected or missing response model')
        self.generation = dict(remote=True, model=self.name, reported_model=served, turn=turn)
        return raw


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.headers.get('Authorization', '') != 'Bearer ' + self.server.secret:
            self.send_error(403)
            return
        try:
            size = int(self.headers['Content-Length'])
            if not 0 < size <= 2_000_000:
                raise ValueError('invalid body size')
            body = self.rfile.read(size)
            result = self.server.handle(self.path, body)
            self.send_response(200)
            self.send_header(
                'Content-Type', 'text/event-stream' if result.startswith(b'data:') else 'application/json'
            )
            self.send_header('Content-Length', str(len(result)))
            self.end_headers()
            self.wfile.write(result)
        except Exception as exc:
            self.server.failure = self.server.failure or exc
            self.send_error(500)


@contextmanager
def endpoint(handler, secret):
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        server.handle, server.secret, server.failure = handler, secret, None
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        except Exception as exc:
            if server.failure:
                raise server.failure from exc
            raise
        finally:
            server.shutdown()
            thread.join()
        if server.failure:
            raise server.failure
