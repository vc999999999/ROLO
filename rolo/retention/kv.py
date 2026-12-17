"""Optional, bounded capture of the prompt part of MLX's live attention cache."""

import json
import math
from pathlib import Path
import struct
import tempfile

from ..checks import require
from ..fetch import sha

MODES = ('off', 'fork', 'all')
METADATA = {'format': 'mlx', 'scope': 'prompt'}


class Snapshots:
    def __init__(self, root, mode='off', budget=0):
        require(mode in MODES and type(budget) is int and budget >= 0, 'invalid KV policy')
        self.folder = Path(root) / 'kv'
        self.mode = mode
        self.remaining = budget

    def capture(self, request_id, model, at_fork):
        if self.mode == 'off' or (self.mode == 'fork' and not at_fork):
            return {'status': 'disabled' if self.mode == 'off' else 'not_selected'}
        from mlx_lm.models.cache import KVCache
        import mlx.core as mx

        length = len(model.generation['input_ids'])
        layers = model.cache
        # Reject sliding, hybrid and quantized cache layouts. Never label a partial
        # or reordered window as a dense prefix. Exclude allocator padding and decode.
        if not layers or any(type(layer) is not KVCache or layer.offset < length for layer in layers):
            return {'status': 'unsupported_layout'}
        arrays = {}
        for i, layer in enumerate(layers):
            for kind, x in zip(('K', 'V'), layer.keys_and_values(), strict=True):
                require(x.ndim == 4 and x.shape[0] == 1 and x.shape[2] >= length, 'cache dimensions')
                arrays[f'{i:03d}.{kind}'] = x[:, :, :length, :]
        first = arrays['000.K']
        types = {mx.bfloat16: 'BF16', mx.float16: 'F16', mx.float32: 'F32'}
        if first.dtype not in types or any(
            x.shape != first.shape or x.dtype != first.dtype for x in arrays.values()
        ):
            return {'status': 'unsupported_layout'}
        size = sum(x.nbytes for x in arrays.values())
        if size > self.remaining:
            return {'status': 'budget_exhausted', 'tensor_bytes': size}
        self.folder.mkdir(exist_ok=True)
        dest = self.folder / (request_id + '.safetensors')
        require(not dest.exists(), 'duplicate KV snapshot')
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            part = Path(tmp) / 'prompt.safetensors'
            mx.save_safetensors(
                str(part), {k: mx.contiguous(v) for k, v in arrays.items()}, metadata=METADATA
            )
            stored = part.stat().st_size
            if stored > self.remaining:
                return {'status': 'budget_exhausted', 'tensor_bytes': size}
            part.rename(dest)
        self.remaining -= stored
        return dict(
            status='stored',
            source='native_mlx_prompt',
            file='kv/' + dest.name,
            sha256=sha(dest),
            bytes=stored,
            tensor_bytes=size,
            layers=len(layers),
            shape=list(first.shape),
            dtype=types[first.dtype],
        )


def verify_snapshot(root, request_id, n_tokens, info):
    """Read only the safetensors header and hash the file in chunks, without MLX."""
    require(info['file'] == 'kv/' + request_id + '.safetensors', 'unexpected KV path')
    path = root / info['file']
    require(
        not path.is_symlink()
        and path.resolve().is_relative_to(root.resolve())
        and path.stat().st_size == info['bytes']
        and sha(path) == info['sha256'],
        'KV digest',
    )
    with path.open('rb') as f:
        (size,) = struct.unpack('<Q', f.read(8))
        require(0 < size < 4_000_000, 'KV header length')
        header = json.loads(f.read(size))
    require(header.pop('__metadata__', None) == METADATA, 'KV metadata')
    layers, shape, dtype = info['layers'], info['shape'], info['dtype']
    require(
        info['source'] == 'native_mlx_prompt'
        and 1 <= layers <= 1024
        and len(shape) == 4
        and shape[0] == 1
        and shape[2] == n_tokens
        and all(type(n) is int and n > 0 for n in shape),
        'KV shape',
    )
    width = math.prod(shape) * {'BF16': 2, 'F16': 2, 'F32': 4}[dtype]
    require(set(header) == {f'{i:03d}.{kind}' for i in range(layers) for kind in ('K', 'V')}, 'KV layer keys')
    offsets = []
    for tensor in header.values():
        require(tensor['shape'] == shape and tensor['dtype'] == dtype, 'KV tensor mismatch')
        offsets.append(tensor['data_offsets'])
    require(
        sorted(offsets) == [[i * width, (i + 1) * width] for i in range(2 * layers)]
        and info['tensor_bytes'] == 2 * layers * width == info['bytes'] - size - 8,
        'KV offsets',
    )
