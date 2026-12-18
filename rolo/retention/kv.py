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
        self._kv_geometry = None
        self._group_exhausted = False
        self._group_estimate = None

    def _inspect_geometry(self, model):
        if model is None:
            return self._kv_geometry
        layers = getattr(model, 'cache', None)
        if layers:
            from mlx_lm.models.cache import KVCache
            import mlx.core as mx

            types = {mx.bfloat16: 2, mx.float16: 2, mx.float32: 4}
            if any(type(layer) is not KVCache for layer in layers):
                return False
            first_k, _ = layers[0].keys_and_values()
            if first_k.ndim != 4 or first_k.dtype not in types:
                return False
            for layer in layers:
                for x in layer.keys_and_values():
                    if x.ndim != 4 or x.shape[1] != first_k.shape[1] or x.shape[3] != first_k.shape[3] or x.dtype != first_k.dtype:
                        return False
            self._kv_geometry = (len(layers), int(first_k.shape[1]), int(first_k.shape[3]), types[first_k.dtype])
            return self._kv_geometry
        if self._kv_geometry is not None:
            return self._kv_geometry
        inner = getattr(model, 'model', None)
        args = getattr(inner, 'args', None)
        if args is not None:
            n_layers = getattr(args, 'num_hidden_layers', None)
            n_heads = getattr(args, 'num_key_value_heads', None) or getattr(args, 'num_attention_heads', None)
            n_attn = getattr(args, 'num_attention_heads', None)
            hidden = getattr(args, 'hidden_size', None)
            head_dim = getattr(args, 'head_dim', None) or (hidden // n_attn if hidden and n_attn else None)
            if all(type(v) is int and v > 0 for v in (n_layers, n_heads, head_dim)):
                dtype_bytes = 2
                try:
                    import mlx.core as mx
                    from mlx.utils import tree_flatten

                    params = tree_flatten(inner.parameters())
                    if params:
                        dtype_bytes = {mx.bfloat16: 2, mx.float16: 2, mx.float32: 4}.get(params[0][1].dtype, 2)
                except Exception:
                    pass
                self._kv_geometry = (n_layers, n_heads, head_dim, dtype_bytes)
                return self._kv_geometry
        return None

    def estimate_bytes(self, model, token_counts):
        """Estimate safetensors bytes across a branch group with a >=2% header safety margin."""
        if self.mode == 'off' or not token_counts:
            return 0
        geom = self._inspect_geometry(model)
        if not geom:
            return 0
        n_layers, kv_heads, head_dim, dtype_bytes = geom
        total = 0
        for n_tokens in token_counts:
            require(type(n_tokens) is int and n_tokens >= 0, 'invalid token count for KV estimate')
            tensor_bytes = 2 * n_layers * kv_heads * n_tokens * head_dim * dtype_bytes
            with_margin = max(math.ceil(tensor_bytes * 1.02), tensor_bytes + 256 * n_layers + 256)
            total += with_margin
        return total

    def reserve_group(self, estimated_bytes):
        require(type(estimated_bytes) is int and estimated_bytes >= 0, 'invalid KV group estimate')
        if self.mode == 'off':
            self._group_exhausted = False
            self._group_estimate = None
            return True
        self._group_estimate = estimated_bytes
        if estimated_bytes > self.remaining:
            self._group_exhausted = True
            return False
        self._group_exhausted = False
        return True

    def clear_group(self):
        self._group_exhausted = False
        self._group_estimate = None

    def capture(self, request_id, model, at_fork):
        if self.mode == 'off' or (self.mode == 'fork' and not at_fork):
            if self.mode != 'off':
                self._inspect_geometry(model)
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
        self._kv_geometry = (len(layers), int(first.shape[1]), int(first.shape[3]), {'BF16': 2, 'F16': 2, 'F32': 4}[types[first.dtype]])
        size = sum(x.nbytes for x in arrays.values())
        if self._group_exhausted:
            return {
                'status': 'budget_exhausted',
                'tensor_bytes': size,
                'estimated_group_bytes': self._group_estimate,
            }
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
