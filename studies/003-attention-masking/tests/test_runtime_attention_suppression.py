"""T1–T13 on real MLX SDPA and tiny Qwen2 modules (no checkpoint writes)."""
import importlib.metadata
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.qwen2 import Model, ModelArgs
from mlx_lm.models.cache import KVCache

from intervention.runtime_attention_suppression import (
    DegenerateMaskError, NestedInterceptionError, SuppressedAttentionWrapper,
    normalize_mask, suppression_mask, suppress_attention,
)


def npy(x):
    return np.array(x.astype(mx.float32))


def tiny():
    mx.random.seed(5)
    m = Model(ModelArgs(model_type='qwen2', hidden_size=16, num_hidden_layers=3,
                        intermediate_size=32, num_attention_heads=4,
                        num_key_value_heads=2, rms_norm_eps=1e-6,
                        vocab_size=32, max_position_embeddings=64,
                        rope_theta=10000, tie_word_embeddings=True))
    mx.eval(m.parameters())
    return m


def test_T1_nonuniform_scores_gqa_manual_reference():
    q = mx.array(np.arange(32).reshape(1, 4, 4, 2) / 31, mx.float32)
    k = mx.array(np.arange(16).reshape(1, 2, 4, 2) / 10, mx.float32)
    v = mx.sin(k * 3)
    mask = suppression_mask('causal', [[(1, 3)]], (1, 4, 4, 4))
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=.7, mask=mask)
    kr, vr = np.repeat(npy(k), 2, axis=1), np.repeat(npy(v), 2, axis=1)
    scores = npy(q) @ kr.swapaxes(-1, -2) * .7 + npy(mask)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(npy(out), weights @ vr, atol=2e-6)
    assert np.all(weights[:, :, 3, 1:3] == 0)


def test_T2_T3_conditional_replacement_multiple_spans_and_internal_attention():
    base = mx.array([[0., -np.inf, -np.inf, -np.inf],
                     [-.125, 0, -np.inf, -np.inf],
                     [-7.25, -.3, 0, -np.inf], [-.75, -.1, -.2, 0]])
    old = npy(base).copy()
    out = npy(suppression_mask(base, [[(0, 1), (2, 3)]], (1, 2, 4, 4)))[0, 0]
    expected = old.copy(); expected[3, [0, 2]] = -np.inf
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(npy(base), old)


def test_T4_empty_spans_bit_identical_native_model():
    model = tiny(); x = mx.array([[1, 2, 3, 4]])
    baseline = model(x); mx.eval(baseline)
    with suppress_attention(model, [[]], [1]) as run:
        empty = run(x)
    assert npy(empty).tobytes() == npy(baseline).tobytes()


def test_T5_finite_sentinel_semantic_degeneracy():
    base = mx.full((4, 4), -10000.)
    valid = mx.zeros((4, 4), dtype=mx.bool_)
    with pytest.raises(DegenerateMaskError):
        suppression_mask(base, [[(1, 2)]], (1, 2, 4, 4), valid=valid)
    # Without metadata the finite sentinel is a bias, not a hard exclusion.
    assert suppression_mask(base, [[(1, 2)]], (1, 2, 4, 4)) is not None
    with pytest.raises(DegenerateMaskError):
        suppression_mask(mx.full((4, 4), -float('inf')), [[]], (1, 2, 4, 4))


@pytest.mark.parametrize('layout,shape', [(None,(4,4)), ('BQK',(2,4,4)),
                                        ('HQK',(4,4,4)), (None,(2,4,4,4))])
def test_T6_shapes_batch_not_heads_gqa(layout, shape):
    mask = suppression_mask(mx.zeros(shape), [[(1, 2)], [(2, 3)]],
                            (2, 4, 4, 4), layout=layout)
    q = mx.ones((2, 4, 4, 2)); k = mx.ones((2, 2, 4, 2))
    y = mx.fast.scaled_dot_product_attention(q, k, k, scale=.5, mask=mask)
    assert y.shape == (2, 4, 4, 2)
    assert not mx.any(mx.isnan(y)).item()
    m = np.broadcast_to(npy(mask), (2,4,4,4))
    assert np.isneginf(m[0,:,2:,1]).all()
    assert np.isneginf(m[1,:,3:,2]).all()
    assert np.isfinite(m[1,:,2,1]).all()


def test_T6_ambiguous_layout_rejected():
    with pytest.raises(ValueError, match='3D'):
        suppression_mask(mx.zeros((2,4,4)), [[],[]], (2,4,4,4))
    with pytest.raises(ValueError, match='broadcast'):
        normalize_mask(mx.zeros((3,4,4)), (2,4,4,4), layout='BQK')


def test_T7_rectangular_lower_right_alignment_and_prefill_rejection():
    mask = npy(normalize_mask('causal', (1,4,2,5)))[0,0]
    np.testing.assert_array_equal(np.isfinite(mask), [[1,1,1,1,0],[1,1,1,1,1]])
    with pytest.raises(ValueError, match='square'):
        suppression_mask('causal', [[(1,2)]], (1,4,2,5))


@pytest.mark.parametrize('dtype', [mx.float32, mx.float16, mx.bfloat16])
def test_T8_real_dtype_sdpa_and_versions(dtype):
    assert importlib.metadata.version('mlx')
    assert importlib.metadata.version('mlx_lm')
    base = mx.full((4,4), -.25, dtype=dtype)
    mask = suppression_mask(base, [[(1,3)]], (1,4,4,4), dtype)
    assert mask.dtype == dtype
    assert np.isneginf(npy(mask)[0,0,3,1:3]).all()
    assert npy(mask)[0,0,3,0] == -.25
    q = mx.ones((1,4,4,2), dtype=dtype)
    k = mx.ones((1,2,4,2), dtype=dtype)
    out = mx.fast.scaled_dot_product_attention(q,k,k,scale=.5,mask=mask)
    assert not bool(mx.any(mx.isnan(out)).item())


def test_T9_T11_interception_identity_and_baseline_restoration():
    model = tiny(); x = mx.array([[1,2,3,4]])
    original = [l.self_attn for l in model.model.layers]
    base = model(x); mx.eval(base)
    with suppress_attention(model, [[(1,3)]], [1]) as run:
        wrapper = model.model.layers[1].self_attn
        assert isinstance(wrapper, SuppressedAttentionWrapper)
        assert model.model.layers[0].self_attn is original[0]
        edited = run(x)
        assert wrapper.calls == 1
        assert not np.array_equal(npy(base), npy(edited))
    assert all(l.self_attn is a for l,a in zip(model.model.layers,original))
    np.testing.assert_array_equal(npy(model(x)), npy(base))
    with pytest.raises(ValueError):
        with suppress_attention(model, [[(1,8)]], [0,1]) as run:
            run(x)
    assert all(l.self_attn is a for l,a in zip(model.model.layers,original))
    np.testing.assert_array_equal(npy(model(x)), npy(base))


def test_T10_partial_install_rollback_and_lock_release():
    model = tiny(); originals = [l.self_attn for l in model.model.layers]
    layer = model.model.layers[1]; cls = type(layer)
    class FailingLayer(cls):
        def __setattr__(self, name, value):
            if name == 'self_attn' and isinstance(value, SuppressedAttentionWrapper):
                super().__setattr__(name, value)
                raise RuntimeError('simulated assignment failure after mutation')
            super().__setattr__(name, value)
    object.__setattr__(layer, '__class__', FailingLayer)
    with pytest.raises(RuntimeError, match='simulated'):
        with suppress_attention(model, [[(1,2)]], [0,1,2]):
            pass
    assert all(l.self_attn is a for l,a in zip(model.model.layers,originals))
    with suppress_attention(model, [[(1,2)]], [0]):
        pass


def test_T12_nested_concurrent_and_unrelated_forward_rejected():
    model = tiny(); x = mx.array([[1,2,3,4]])
    with suppress_attention(model, [[(1,2)]], [1]) as run:
        def enter():
            with suppress_attention(model, [[]], [0]):
                pass
        for fn in (enter, lambda: model(x)):
            with pytest.raises(NestedInterceptionError): fn()
            with ThreadPoolExecutor(1) as pool:
                with pytest.raises(NestedInterceptionError): pool.submit(fn).result()
        with ThreadPoolExecutor(1) as pool:
            with pytest.raises(NestedInterceptionError): pool.submit(run,x).result()
        run(x)
    with pytest.raises(NestedInterceptionError): run(x)


def test_T13_cache_rejection_without_mutating_caller_cache():
    model = tiny(); x = mx.array([[1,2,3,4]])
    cache = KVCache(); cache.update_and_fetch(mx.ones((1,2,1,4)), mx.ones((1,2,1,4)))
    with suppress_attention(model, [[(1,2)]], [1]) as run:
        with pytest.raises(ValueError, match='cache'): run(x, cache=[cache]*3)
        with pytest.raises(ValueError, match='cache'):
            model.model.layers[1].self_attn.original_module  # original retained
            run(x, [cache]*3)
    assert cache.offset == 1
    wrapper = SuppressedAttentionWrapper(model.model.layers[0].self_attn, [[(1,2)]], 0)
    with pytest.raises(ValueError, match='cache'): wrapper(mx.ones((1,4,16)), cache=cache)


@pytest.mark.parametrize('mask', [mx.array([[float('nan')]]), mx.array([[float('inf')]]),
                                  mx.array([[1]], dtype=mx.int32)])
def test_invalid_mask_rejected(mask):
    with pytest.raises(ValueError): suppression_mask(mask,[[]],(1,2,1,1))


@pytest.mark.parametrize('spans', [[[(0,5)]], [[(-1,2)]], [[(2,2)]], [[(1.0,2)]], []])
def test_invalid_spans_rejected(spans):
    with pytest.raises(ValueError): suppression_mask(None,spans,(1,2,4,4))


def test_boolean_mask_and_float32_penalty_retention():
    mask = normalize_mask(mx.array([[True,False],[True,True]]), (1,2,2,2))
    assert np.isneginf(npy(mask)[0,0,0,1])
    base = mx.full((4,4), -.123456, dtype=mx.float32)
    out = suppression_mask(base, [[(1,2)]], (1,2,4,4), mx.float16)
    assert out.dtype == mx.float32
    assert npy(out)[0,0,3,0] == npy(base)[3,0]


# T14 requires private replay/confirmatory fixtures; see README.


def test_manifest_selection_preserves_failed_interventions_and_shortfall():
    from intervention.part5 import select_qualifying, flip_summary
    rows=[dict(baseline=1.,suppressed=None) for _ in range(160)]
    selected=select_qualifying(rows)
    assert selected['qualified_denominator']==40 and selected['flip_rate']==0
    rows=[dict(baseline=-1.,suppressed=-2.) for _ in range(160)]
    selected=select_qualifying(rows)
    assert selected['status']=='INSUFFICIENT_EVIDENCE' and selected['flip_rate'] is None
    rows[0]['baseline']=float('nan')
    assert flip_summary(rows)['qualified_denominator']==0
    with pytest.raises(ValueError): select_qualifying(rows[:159])


def test_T15_real_tiny_model_benchmark_barriers_and_observations(tmp_path,monkeypatch):
    from intervention import part5
    monkeypatch.setattr(part5,'LAYERS',[1])
    events=[]
    real_eval,real_sync=mx.eval,mx.synchronize
    real_clock=part5.time.perf_counter
    def clock():
        events.append('clock'); return real_clock()
    monkeypatch.setattr(part5.time,'perf_counter',clock)
    def evaluated(*args,**kwargs):
        events.append('eval'); return real_eval(*args,**kwargs)
    def synchronized(*args,**kwargs):
        events.append('sync'); return real_sync(*args,**kwargs)
    monkeypatch.setattr(mx,'eval',evaluated)
    monkeypatch.setattr(mx,'synchronize',synchronized)
    result=part5.benchmark(tiny(),dict(prompt_ids=[1,2,3,4],spans=[[(1,2)]],prompt_sha256='tiny-test'),tmp_path)
    assert result['status']=='COMPLETE'
    assert len(result['observations'])==39
    assert all(v['n']==10 for v in result['summary'].values())
    assert result['decode_latency'].startswith('N/A')
    clocks=[i for i,e in enumerate(events) if e=='clock']
    assert len(clocks)==78
    for start,stop in zip(clocks[::2],clocks[1::2]):
        assert events[start-1]=='sync'
        assert events[stop-1]=='sync'
        assert 'eval' in events[start+1:stop]


@pytest.mark.parametrize('dtype',[mx.float32,mx.float16,mx.bfloat16])
def test_T8_tiny_qwen_model_dtype(dtype):
    model=tiny(); model.set_dtype(dtype)
    with suppress_attention(model,[[(1,3)]],[1]) as run:
        output=run(mx.array([[1,2,3,4]]))
    assert output.dtype==dtype
    assert not mx.any(mx.isnan(output)).item()


def test_T4_T6_empty_batch_layout_is_still_adapted():
    raw=mx.zeros((2,4,4))
    mask=suppression_mask(raw,[[],[]],(2,4,4,4),layout='BQK')
    assert mask.shape==(2,1,4,4)
    q=mx.ones((2,4,4,2)); k=mx.ones((2,2,4,2))
    actual=mx.fast.scaled_dot_product_attention(q,k,k,scale=.5,mask=mask)
    expected=mx.fast.scaled_dot_product_attention(q,k,k,scale=.5,mask=raw[:,None])
    np.testing.assert_array_equal(npy(actual),npy(expected))


def test_T5_suppression_itself_removes_last_semantically_valid_key():
    base=mx.zeros((4,4))
    valid=mx.array([[True,False,False,False], [True,True,False,False],
                    [True,True,True,False], [False,True,False,False]])
    with pytest.raises(DegenerateMaskError):
        suppression_mask(base,[[(1,3)]],(1,2,4,4),valid=valid)
    # Empty spans keep the one eligible key: this is not baseline degeneracy.
    assert suppression_mask(base,[[]],(1,2,4,4),valid=valid) is base
