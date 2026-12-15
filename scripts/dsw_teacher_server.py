"""Standalone OpenAI-compatible SSE server for PAI-DSW (NVIDIA A10 + ModelScope + 4-bit Qwen3)."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import secrets
import threading
import time

from modelscope import snapshot_download
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode()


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


def parse_generation(text, turn, reason):
    try:
        content, calls = decode_calls(text, turn) if reason == 'stop' else (text, [])
    except (ValueError, KeyError, TypeError):
        return text, [], reason
    return content, calls, 'tool_calls' if calls else reason


def build_sse(model_id, turn, text, usage, reason):
    content, calls, reason = parse_generation(text, turn, reason)

    def frame(delta, finish=None):
        return (
            b'data: '
            + canonical(
                dict(
                    id=f'chatcmpl-{turn}',
                    model=model_id,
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


def render_request(tokenizer, req):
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
        messages, tools=req.get('tools'), add_generation_prompt=True, tokenize=False, enable_thinking=False
    )


def make_handler(model_id, model, tokenizer, api_key):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f'[dsw-teacher] {fmt % args}', flush=True)

        def do_GET(self):
            if self.headers.get('Authorization', '') != f'Bearer {api_key}':
                self.send_error(403)
                return
            if self.path == '/v1/models':
                payload = canonical({'object': 'list', 'data': [{'id': model_id, 'object': 'model'}]})
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_error(404)

        def do_POST(self):
            if self.headers.get('Authorization', '') != f'Bearer {api_key}':
                self.send_error(403)
                return
            if self.path != '/v1/chat/completions':
                self.send_error(404)
                return
            try:
                size = int(self.headers['Content-Length'])
                req = json.loads(self.rfile.read(size))
                turn = sum(1 for m in req['messages'] if m['role'] == 'assistant') + 1
                rendered = render_request(tokenizer, req)
                inputs = tokenizer(rendered, add_special_tokens=False, return_tensors='pt').to(model.device)
                prompt_len = int(inputs['input_ids'].shape[1])
                max_new = int(req.get('max_tokens', 1024))
                temp = float(req.get('temperature', 0.7))
                gen_kwargs = dict(
                    max_new_tokens=max_new,
                    do_sample=temp > 0,
                    pad_token_id=tokenizer.eos_token_id,
                )
                if temp > 0:
                    gen_kwargs['temperature'] = temp
                    gen_kwargs['top_p'] = float(req.get('top_p', 0.8))
                    if 'top_k' in req:
                        gen_kwargs['top_k'] = int(req['top_k'])
                with lock, torch.inference_mode():
                    out = model.generate(**inputs, **gen_kwargs)
                gen_ids = out[0][prompt_len:]
                comp_len = int(gen_ids.shape[0])
                eos_id = tokenizer.eos_token_id
                stopped = comp_len > 0 and int(gen_ids[-1]) == eos_id
                reason = 'stop' if stopped or comp_len < max_new else 'length'
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                usage = dict(
                    prompt_tokens=prompt_len,
                    completion_tokens=comp_len,
                    total_tokens=prompt_len + comp_len,
                )
                sse_bytes = build_sse(model_id, turn, text, usage, reason)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(sse_bytes)))
                self.end_headers()
                self.wfile.write(sse_bytes)
            except Exception as exc:
                msg = str(exc).encode(errors='replace')
                self.send_response(500)
                self.send_header('Content-Type', 'text/plain')
                self.send_header('Content-Length', str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen3-14B')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--cache-dir', default='/mnt/workspace/models')
    parser.add_argument('--no-4bit', action='store_true')
    args = parser.parse_args()

    api_key = os.environ.get('ROLO_REMOTE_API_KEY') or ('rolo-' + secrets.token_hex(16))
    print(f'Downloading/loading {args.model} via ModelScope...', flush=True)
    local_dir = snapshot_download(args.model, cache_dir=args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
    kwargs = dict(device_map='auto', torch_dtype=torch.bfloat16, trust_remote_code=False)
    if not args.no_4bit:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(local_dir, **kwargs)
    model.eval()
    print('=' * 60, flush=True)
    print(f'REMOTE_MODEL={args.model}', flush=True)
    print(f'ROLO_REMOTE_API_KEY={api_key}', flush=True)
    print(f'Listening on http://{args.host}:{args.port}', flush=True)
    print('=' * 60, flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(args.model, model, tokenizer, api_key)).serve_forever()


if __name__ == '__main__':
    main()
