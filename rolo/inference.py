"""Local MLX and remote teachers behind a loopback SSE proxy."""

from contextlib import contextmanager
import gc
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import ssl
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .fetch import sha
from .responses import completed, request_body, to_sse
from .storage import canonical


class ModelAdapter:
    """Protocol adapter decoupling chat template rendering, thinking extraction and tool call parsing."""

    thinking_delimiters = ('<think>', '</think>')

    def decode_calls(self, text, turn):
        raise NotImplementedError

    def format_generation(self, reasoning, content, tool_calls):
        raise NotImplementedError

    def split_thinking(self, text):
        open_tag, close_tag = self.thinking_delimiters
        pattern = rf'^\s*{re.escape(open_tag)}(.*?){re.escape(close_tag)}\s*(.*)$'
        m = re.match(pattern, text, flags=re.S)
        if m:
            return m.group(1), m.group(2)
        return None, text

    def has_unclosed_thinking(self, body):
        open_tag, close_tag = self.thinking_delimiters
        return open_tag in body or close_tag in body

    def parse_generation(self, text, turn, reason):
        """Keep malformed tool output as evidence. Never dispatch part of a call."""
        _, body = self.split_thinking(text)
        if self.has_unclosed_thinking(body):
            return body, [], reason, 'unclosed_thinking'
        try:
            content, calls = self.decode_calls(body, turn) if reason == 'stop' else (body, [])
        except (ValueError, KeyError, TypeError) as exc:
            return body, [], reason, f'invalid_tool_call: {exc}'
        return content, calls, 'tool_calls' if calls else reason, None

    def sse(self, model, turn, text, usage, reason):
        content, calls, reason, _ = self.parse_generation(text, turn, reason)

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

    def normalize_messages(self, req):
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
        return messages

    def render_request(self, tokenizer, req, thinking=False):
        messages = self.normalize_messages(req)
        return tokenizer.apply_chat_template(
            messages, tools=req['tools'], add_generation_prompt=True, tokenize=False, enable_thinking=thinking
        )


class QwenXMLAdapter(ModelAdapter):
    """Default Qwen3 `<think>...</think>` + `<tool_call>{JSON}</tool_call>` adapter."""

    name = 'qwen_xml'

    def decode_calls(self, text, turn):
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

    def format_generation(self, reasoning, content, tool_calls):
        pieces = []
        if reasoning:
            open_tag, close_tag = self.thinking_delimiters
            pieces.append(f'{open_tag}{reasoning}{close_tag}\n')
        if content:
            pieces.append(content)
        for tc in tool_calls or []:
            fn = tc['function']
            args = json.loads(fn['arguments']) if isinstance(fn['arguments'], str) else fn['arguments']
            pieces.append('<tool_call>' + canonical({'name': fn['name'], 'arguments': args}).decode() + '</tool_call>')
        return ''.join(pieces)


class JSONToolAdapter(ModelAdapter):
    """Generic JSON / fenced-JSON tool-call adapter for Llama / DeepSeek / OpenAI-native JSON formats."""

    name = 'json'

    def decode_calls(self, text, turn):
        stripped = text.strip()
        if not stripped:
            return '', []
        fenced = re.fullmatch(r'```(?:json)?\s*(\{.*\}|\[.*\])\s*```', stripped, flags=re.S)
        candidate = fenced.group(1) if fenced else stripped
        if not candidate.startswith(('{', '[')):
            return stripped, []
        try:
            parsed = json.loads(candidate)
        except ValueError as exc:
            if fenced:
                raise ValueError('invalid fenced JSON tool call') from exc
            return stripped, []
        items = parsed.get('tool_calls') if isinstance(parsed, dict) and 'tool_calls' in parsed else (
            [parsed] if isinstance(parsed, dict) and 'name' in parsed and 'arguments' in parsed else (
                parsed if isinstance(parsed, list) else None
            )
        )
        if items is None:
            return stripped, []
        calls = []
        for item in items:
            fn = item.get('function', item) if isinstance(item, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get('name'), str):
                raise ValueError('invalid JSON tool call')
            args = fn.get('arguments')
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError('invalid JSON tool arguments')
            calls.append(
                {
                    'index': len(calls),
                    'id': f'call_{turn}_{len(calls)}',
                    'type': 'function',
                    'function': {'name': fn['name'], 'arguments': canonical(args).decode()},
                }
            )
        return '', calls

    def format_generation(self, reasoning, content, tool_calls):
        pieces = []
        if reasoning:
            open_tag, close_tag = self.thinking_delimiters
            pieces.append(f'{open_tag}{reasoning}{close_tag}\n')
        if tool_calls:
            normalized = []
            for tc in tool_calls:
                fn = tc['function']
                args = json.loads(fn['arguments']) if isinstance(fn['arguments'], str) else fn['arguments']
                normalized.append({'name': fn['name'], 'arguments': args})
            payload = normalized[0] if len(normalized) == 1 else {'tool_calls': normalized}
            pieces.append(canonical(payload).decode())
        elif content:
            pieces.append(content)
        return ''.join(pieces)

    def render_request(self, tokenizer, req, thinking=False):
        messages = self.normalize_messages(req)
        try:
            return tokenizer.apply_chat_template(
                messages, tools=req['tools'], add_generation_prompt=True, tokenize=False, enable_thinking=thinking
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages, tools=req['tools'], add_generation_prompt=True, tokenize=False
            )


DEFAULT_ADAPTER = QwenXMLAdapter()
ADAPTERS = {
    'qwen_xml': DEFAULT_ADAPTER,
    'json': JSONToolAdapter(),
}


def resolve_adapter(adapter):
    if adapter is None:
        return DEFAULT_ADAPTER
    if isinstance(adapter, ModelAdapter):
        return adapter
    if isinstance(adapter, str) and adapter in ADAPTERS:
        return ADAPTERS[adapter]
    raise ValueError(f'unknown model adapter: {adapter}')


def decode_calls(text, turn, *, adapter=DEFAULT_ADAPTER):
    return resolve_adapter(adapter).decode_calls(text, turn)


def split_thinking(text, *, adapter=DEFAULT_ADAPTER):
    return resolve_adapter(adapter).split_thinking(text)


def parse_generation(text, turn, reason, *, adapter=DEFAULT_ADAPTER):
    return resolve_adapter(adapter).parse_generation(text, turn, reason)


def sse(model, turn, text, usage, reason, *, adapter=DEFAULT_ADAPTER):
    return resolve_adapter(adapter).sse(model, turn, text, usage, reason)


def render_request(tokenizer, req, thinking=False, *, adapter=DEFAULT_ADAPTER):
    # Pi sends OpenAI wire format. Normalize a new copy via adapter, keeping physical request untouched.
    return resolve_adapter(adapter).render_request(tokenizer, req, thinking=thinking)


class LocalModel:
    def __init__(
        self,
        spec,
        directory,
        thinking=False,
        *,
        session_seed=None,
        context_limit=8192,
        adapter=DEFAULT_ADAPTER,
        gc_interval=16,
        gc_memory_gb=None,
    ):
        from mlx_lm import load

        self.name = spec['id']
        self.thinking = thinking
        self.session_seed = session_seed
        self.context_limit = context_limit
        self.adapter = resolve_adapter(adapter)
        self.gc_interval = gc_interval
        self.gc_memory_gb = gc_memory_gb
        self._cold_resets = 0
        self._oom_failures = 0
        self._last_peak_gb = 0.0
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

    def _maybe_reclaim_memory(self, mx, *, force=False):
        active_gb = 0.0
        get_active = getattr(mx, 'get_active_memory', None) or getattr(getattr(mx, 'metal', None), 'get_active_memory', None)
        if get_active:
            try:
                active_gb = float(get_active()) / 1e9
            except Exception:
                active_gb = 0.0
        over_threshold = self.gc_memory_gb is not None and max(active_gb, self._last_peak_gb) >= self.gc_memory_gb
        periodic = bool(self.gc_interval and self._cold_resets % self.gc_interval == 0)
        if force or self._oom_failures > 0 or over_threshold or periodic:
            gc.collect()
            clear_fn = getattr(mx, 'clear_cache', None) or getattr(getattr(mx, 'metal', None), 'clear_cache', None)
            if clear_fn:
                clear_fn()
            self._oom_failures = 0
            return True
        return False

    def __call__(self, body, turn):
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        req = json.loads(body)
        if req['model'] != self.name or not req['stream']:
            raise ValueError('unexpected deployment')
        rendered = self.adapter.render_request(self.tokenizer, req, thinking=self.thinking)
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
            self._cold_resets += 1
            self._maybe_reclaim_memory(mx)
            self.cache = make_prompt_cache(self.model)
        pieces, tokens, logprobs, last = [], [], [], None
        try:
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
        except (MemoryError, RuntimeError):
            self._oom_failures += 1
            self.cache = None
            self._maybe_reclaim_memory(mx, force=True)
            raise
        if last is None:
            raise RuntimeError('empty generation stream')
        self._last_peak_gb = float(getattr(last, 'peak_memory', 0.0) or 0.0)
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
        if getattr(self.adapter, 'name', 'qwen_xml') != 'qwen_xml':
            self.generation['adapter'] = self.adapter.name
        return self.adapter.sse(self.name, turn, text, usage, last.finish_reason)


class OpenAICompatibleLocalModel:
    """Local GPU server backend (vLLM / SGLang) capturing token IDs and logprobs with origin='vllm_local'."""

    def __init__(
        self,
        model_id,
        base_url,
        *,
        tokenizer=None,
        api_key=None,
        thinking=False,
        session_seed=None,
        context_limit=32768,
        timeout=360,
        adapter=DEFAULT_ADAPTER,
    ):
        self.name = model_id
        self.tokenizer = tokenizer
        self.thinking = thinking
        self.session_seed = session_seed
        self.context_limit = context_limit
        self.timeout = timeout
        self.api_key = api_key
        self.adapter = resolve_adapter(adapter)
        url = urlsplit(base_url)
        if (
            not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or url.scheme not in ('http', 'https')
        ):
            raise ValueError('provide a base URL without credentials, query or fragment')
        if url.scheme == 'http' and url.hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise ValueError('use HTTPS or a local loopback tunnel for vLLM/SGLang inference')
        self.url = base_url.rstrip('/')
        if not self.url.endswith('/chat/completions'):
            self.url += ('' if self.url.endswith('/v1') else '/v1') + '/chat/completions'
        self.opener = build_opener(_NoRedirect)
        self.attempt_index = -1
        self.reset_cache()

    def reset_cache(self):
        self.generation = None
        self.cache = None

    def __call__(self, body, turn):
        req = json.loads(body)
        if req['model'] != self.name or not req.get('stream'):
            raise ValueError('unexpected deployment')
        if turn == 1:
            self.attempt_index += 1
        base = self.session_seed if self.session_seed is not None else 1729 + self.attempt_index * 100
        seed = base + turn - 1
        payload = dict(
            model=self.name,
            messages=req['messages'],
            tools=req.get('tools') or [],
            stream=False,
            logprobs=True,
            return_token_ids=True,
            seed=seed,
            max_tokens=req.get('max_completion_tokens', req['max_tokens']),
            chat_template_kwargs={'enable_thinking': self.thinking},
        )
        for param in ('temperature', 'top_p', 'top_k'):
            if param in req:
                payload[param] = req[param]
        headers = {'Content-Type': 'application/json', 'Accept': 'application/json', 'Accept-Encoding': 'identity'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        request = Request(self.url, data=canonical(payload), headers=headers, method='POST')
        with self.opener.open(request, timeout=self.timeout) as resp:
            data = json.loads(b''.join(resp))
        choice = data['choices'][0]
        msg = choice['message']
        content = msg.get('content') or ''
        reasoning = msg.get('reasoning_content')
        text = self.adapter.format_generation(reasoning, content, msg.get('tool_calls') or [])
        raw_reason = choice.get('finish_reason') or 'stop'
        finish_reason = 'length' if raw_reason == 'length' else 'stop'

        input_ids = data.get('prompt_token_ids') or choice.get('prompt_token_ids')
        if input_ids is None and self.tokenizer is not None:
            rendered = self.adapter.render_request(self.tokenizer, req, thinking=self.thinking)
            input_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        if not isinstance(input_ids, list):
            raise ValueError('vLLM/SGLang response missing prompt_token_ids (enable return_token_ids or attach tokenizer)')

        lp_items = (choice.get('logprobs') or {}).get('content') or []
        token_ids = choice.get('token_ids')
        if token_ids is None and lp_items and all('token_id' in item for item in lp_items):
            token_ids = [int(item['token_id']) for item in lp_items]
        if not isinstance(token_ids, list):
            raise ValueError('vLLM/SGLang response missing token_ids (enable return_token_ids=True)')
        logprobs = [float(item['logprob']) for item in lp_items]
        if len(logprobs) != len(token_ids):
            raise ValueError('vLLM/SGLang token_ids and logprobs length mismatch')

        raw_usage = data.get('usage') or {}
        cached = int(((raw_usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0)
        usage = dict(
            prompt_tokens=len(input_ids),
            completion_tokens=len(token_ids),
            total_tokens=len(input_ids) + len(token_ids),
            prompt_tokens_details={'cached_tokens': cached},
        )
        self.generation = dict(
            origin='vllm_local',
            remote=False,
            input_ids=[int(x) for x in input_ids],
            token_ids=[int(x) for x in token_ids],
            logprobs=logprobs,
            seed=seed,
            output=text,
            usage=usage,
            finish_reason=finish_reason,
        )
        if getattr(self.adapter, 'name', 'qwen_xml') != 'qwen_xml':
            self.generation['adapter'] = self.adapter.name
        return self.adapter.sse(self.name, turn, text, usage, finish_reason)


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


TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
FATAL_ERROR_TAGS = frozenset({
    'unsupported_parameter',
    'unsupported_value',
    'invalid_request_error',
    'invalid_api_key',
    'model_not_found',
    'insufficient_quota',
    'permission_denied',
    'billing_hard_limit_reached',
    'context_length_exceeded',
    'organization must be verified',
    'invalid_function_parameters',
})
FATAL_VALUE_ERRORS = (
    'unexpected deployment',
    'credential echoed by remote inference',
    'unexpected or missing response model',
    'model changed within a response',
    'endpoint path does not match protocol',
)


def is_fatal_remote_error(exc):
    msg = str(exc)
    if isinstance(exc, ValueError) and any(tag in msg for tag in FATAL_VALUE_ERRORS):
        return True
    if isinstance(exc, RuntimeError) and msg.startswith('remote inference HTTP '):
        parts = msg.split()
        code = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
        if code not in TRANSIENT_HTTP_CODES or any(tag in msg for tag in FATAL_ERROR_TAGS):
            return True
    return False


class RemoteModel:
    """Use an explicit remote protocol. The Pi side always speaks chat-completion SSE."""

    def __init__(self, model_id, base_url, api_key=None, timeout=360, *, expected_model=None,
                 protocol='chat-completions-sse', max_retries=2, backoff_base=0.5):
        if type(max_retries) is not int or max_retries < 0 or backoff_base < 0:
            raise ValueError('invalid retry policy')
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
        self.max_retries = max_retries
        self.backoff_base = backoff_base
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
        retries = []
        response = None
        upstream_raw = None
        served = None
        for attempt in range(self.max_retries + 1):
            request = Request(self.url, data=body, headers=headers, method='POST')
            try:
                with self.opener.open(request, timeout=self.timeout) as resp:
                    # A complete SSE terminal event is required before acting on the model's output.
                    raw = b''.join(resp)
                if self.api_key and self.api_key.encode() in raw:
                    raise ValueError('credential echoed by remote inference')
                if self.protocol == 'responses':
                    upstream_raw = raw
                    response = completed(raw)
                    raw = to_sse(response, turn)
                served = reported_model(raw)
                if self.expected_model and served != self.expected_model:
                    raise ValueError('unexpected or missing response model')
                break
            except HTTPError as exc:
                # Never forward an error body, even on a private run. Report only known categories.
                data = exc.read(65536).lower()
                tags = ('unsupported_parameter', 'unsupported_value', 'invalid_request_error', 'invalid_api_key',
                        'model_not_found', 'insufficient_quota', 'rate_limit_exceeded', 'permission_denied',
                        'billing_hard_limit_reached', 'context_length_exceeded', 'organization must be verified',
                        'codex', 'responses api', 'chat completions', 'max_output_tokens', 'reasoning.effort',
                        'parallel_tool_calls', 'invalid_function_parameters', 'service_tier', 'store')
                matched = [t for t in tags if t.encode() in data]
                label = ', '.join(matched)
                message = f'remote inference HTTP {exc.code} {label}'.rstrip()
                transient = exc.code in TRANSIENT_HTTP_CODES and not FATAL_ERROR_TAGS.intersection(matched)
                if not transient or attempt >= self.max_retries:
                    raise RuntimeError(message) from None
                reason = message
            except (URLError, TimeoutError, ConnectionError, HTTPException, ssl.SSLError) as exc:
                reason = f'{type(exc).__name__}: {str(exc)[:160]}'
                if attempt >= self.max_retries:
                    raise RuntimeError(f'remote inference transport error ({reason})') from None
            except ValueError as exc:
                msg = str(exc)
                truncated_stream = isinstance(exc, json.JSONDecodeError) or msg in (
                    'incomplete SSE',
                    'missing response.completed',
                )
                if not truncated_stream or attempt >= self.max_retries:
                    raise
                reason = f'truncated stream: {msg[:160]}'
            delay = self.backoff_base * (2 ** attempt)
            if delay > 0:
                time.sleep(delay)
            retries.append(dict(attempt=attempt + 1, reason=reason, backoff_ms=round(delay * 1000)))
        if self.protocol == 'responses':
            self.upstream = (body, upstream_raw)
            self.history = [*native['input'], *response['output']]
        self.generation = dict(
            remote=True,
            model=self.name,
            reported_model=served,
            turn=turn,
            transport_retries=retries,
        )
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
