"""Reversible, uncached Qwen attention-mask interception; no weight writes.

Use ``with suppress_attention(model, spans, layers) as run: run(tokens)``.
Only the returned callable may invoke the model while the context owns it.
Spans are a sequence of interval lists, one per batch item. Padding requires
explicit Valid metadata; rectangular/chunked prefill is deliberately unsupported.
"""
from contextlib import contextmanager
import threading

import mlx.core as mx
import mlx.nn as nn


class DegenerateMaskError(ValueError):
    """At least one query/head has no semantically eligible key."""


class NestedInterceptionError(RuntimeError):
    """The model is already exclusively owned or called outside its owner."""


_DTYPES = (mx.float32, mx.float16, mx.bfloat16)
_LOCK_CREATION = threading.Lock()


def _shape(array, shape, layout):
    if array.ndim == 2:
        array = array[None, None, :, :]
    elif array.ndim == 3:
        if layout not in ('BQK', 'HQK'):
            raise ValueError('3D masks require explicit BQK or HQK layout')
        array = array[:, None, :, :] if layout == 'BQK' else array[None, :, :, :]
    elif array.ndim != 4:
        raise ValueError('mask must have 2, 3, or 4 dimensions')
    if any(a not in (1, b) for a, b in zip(array.shape, shape)):
        raise ValueError(f'mask {array.shape} cannot broadcast to {shape}')
    return array


def normalize_mask(mask, shape, dtype=mx.float32, layout=None):
    """Return a compact 4D additive mask, broadcastable to B,Hq,Q,K."""
    if dtype not in _DTYPES:
        raise ValueError('unsupported attention dtype')
    b, h, q, k = shape
    if min(shape) <= 0:
        raise ValueError('attention dimensions must be positive')
    if mask is None:
        return mx.zeros((1, 1, q, k), dtype=dtype)
    if isinstance(mask, str):
        if mask != 'causal':
            raise ValueError('unknown mask string')
        allowed = mx.arange(k)[None, :] <= mx.arange(q)[:, None] + k - q
        return mx.where(allowed, mx.array(0, dtype), mx.array(-float('inf'), dtype))[None, None]
    if not isinstance(mask, mx.array):
        raise ValueError('mask must be an MLX array, None, or causal')
    mask = _shape(mask, shape, layout)
    if mask.dtype == mx.bool_:
        return mx.where(mask, mx.array(0, dtype), mx.array(-float('inf'), dtype))
    if mask.dtype not in _DTYPES:
        raise ValueError('additive masks require floating dtype')
    if bool(mx.any(mx.isnan(mask) | (mask == float('inf'))).item()):
        raise ValueError('mask contains NaN or positive infinity')
    # Retain the input dtype: narrowing a float32 bias would violate M=C.
    return mask


def suppression_mask(mask, spans, shape, dtype=mx.float32, layout=None, valid=None):
    """M = where(q >= max(span ends) and k in union(spans), -inf, C)."""
    b, h, q, k = shape
    if q != k:
        raise ValueError('only uncached square prefill has an exact position mapping')
    if len(spans) != b:
        raise ValueError('spans must contain one interval list per batch item')
    rows = []
    for intervals in spans:
        keys = mx.zeros((k,), dtype=mx.bool_)
        end = q + 1
        for start, stop in intervals:
            if (type(start) is not int or type(stop) is not int or
                    not 0 <= start < stop <= k):
                raise ValueError('invalid half-open span')
            keys = keys | ((mx.arange(k) >= start) & (mx.arange(k) < stop))
        if intervals:
            end = max(stop for _, stop in intervals)
        rows.append((mx.arange(q)[:, None] >= end) & keys[None, :])
    base = normalize_mask(mask, shape, dtype, layout)
    blocked = mx.stack(rows)[:, None]
    eligible = (base > -float('inf')) & ~blocked
    if valid is not None:
        if not isinstance(valid, mx.array) or valid.dtype != mx.bool_:
            raise ValueError('Valid must be a boolean MLX array')
        eligible = eligible & _shape(valid, shape, layout)
    if bool(mx.any(~mx.any(eligible, axis=-1)).item()):
        raise DegenerateMaskError('query row has no eligible keys')
    if not any(spans):
        # Native masks retain their exact path; explicit 3D layouts still need
        # normalization because native SDPA interprets rank 3 as HQK.
        return base if isinstance(mask, mx.array) and mask.ndim == 3 else mask
    return mx.where(blocked, mx.array(-float('inf'), base.dtype), base)


class SuppressedAttentionWrapper(nn.Module):
    def __init__(self, original_module, spans, layer_idx, *, layout=None, valid=None,
                 owner=None):
        super().__init__()
        self.original_module = original_module
        self.spans = tuple(tuple(tuple(s) for s in row) for row in spans)
        self.layer_idx = layer_idx
        self.layout, self.valid = layout, valid
        object.__setattr__(self, '_owner', owner)
        object.__setattr__(self, 'calls', 0)

    def __call__(self, x, mask=None, cache=None):
        if self._owner is not None:
            self._owner.check_call()
        if cache is not None:
            raise ValueError('uncached prefill only; caller caches are not accepted')
        b, q, _ = x.shape
        heads = self.original_module.n_heads
        combined = suppression_mask(mask, self.spans, (b, heads, q, q),
                                    x.dtype, self.layout, self.valid)
        object.__setattr__(self, 'calls', self.calls + 1)
        return self.original_module(x, mask=combined, cache=None)


class _OwnedForward:
    def __init__(self, model):
        self.model = model
        self.thread = threading.get_ident()
        self.calling = False
        self.active = True

    def check_call(self):
        if not self.active or threading.get_ident() != self.thread or not self.calling:
            raise NestedInterceptionError('use the context-owned forward callable')

    def __call__(self, *args, **kwargs):
        if not self.active or threading.get_ident() != self.thread or self.calling:
            raise NestedInterceptionError('invalid or reentrant model owner')
        if kwargs.get('cache') is not None or len(args) > 1:
            raise ValueError('pass only input tokens; caches are not retained')
        self.calling = True
        try:
            result = self.model(*args, **kwargs)
            # Realize within ownership so no lazy model work survives restoration.
            mx.eval(result)
            return result
        finally:
            self.calling = False


@contextmanager
def suppress_attention(model, spans, layers=range(36, 64), *, layout=None, valid=None):
    """Own the instance exclusively, install atomically, restore exact identities.

    Concurrent calls which were already in flight before entry are unsupported:
    the caller must quiesce the model before acquiring ownership. All new direct
    calls, nested contexts, and cross-thread calls during ownership are rejected.
    No caches are created or retained, including after a failed forward.
    """
    with _LOCK_CREATION:
        lock = getattr(model, '_attention_suppression_lock', None)
        if lock is None:
            lock = threading.Lock()
            object.__setattr__(model, '_attention_suppression_lock', lock)
    if not lock.acquire(blocking=False):
        raise NestedInterceptionError('model already intercepted')
    originals = []
    original_class = type(model)
    owner = _OwnedForward(model)
    try:
        indices = tuple(layers)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError('layers must be nonempty and distinct')
        blocks = model.model.layers
        if any(type(i) is not int or not 0 <= i < len(blocks) for i in indices):
            raise ValueError('layer index out of bounds')
        class OwnedModel(original_class):
            def __call__(self, *args, **kwargs):
                owner.check_call()
                return super().__call__(*args, **kwargs)
        object.__setattr__(model, '__class__', OwnedModel)
        for i in indices:
            layer = blocks[i]
            original = layer.self_attn
            # Register before assignment, including setters that mutate then raise.
            originals.append((layer, original))
            layer.self_attn = SuppressedAttentionWrapper(original, spans, i,
                                                        layout=layout, valid=valid, owner=owner)
        yield owner
    finally:
        try:
            for layer, original in reversed(originals):
                layer.self_attn = original
        finally:
            owner.active = False
            object.__setattr__(model, '__class__', original_class)
            lock.release()
