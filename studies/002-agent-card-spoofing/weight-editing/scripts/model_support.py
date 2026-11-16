"""Numeric functions copied verbatim from the original experiment; see data/provenance.json."""

import math
import hashlib
import numpy as np
RANK = 4
SCALE = 2.0
CONTROL_SEED = 1729

import mlx.core as mx

import mlx.nn as nn

from types import SimpleNamespace

SOFTCAP = 30.0

FC = SimpleNamespace(SCALE=2.0)

class M8Error(RuntimeError):
    """A refusal; ``reason`` is the machine-readable code."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail

def _text_model(model):
    lm = getattr(model, "language_model", None)
    return lm if lm is not None else model

def _inner(model):
    return _text_model(model).model

def softcap_of(model):
    return getattr(_text_model(model), "final_logit_softcapping", None)

def _forward(model, ids, cache=None):
    import mlx.core as mx

    sc = softcap_of(model)
    if sc is None or float(sc) != SOFTCAP:
        raise M8Error("softcap_missing", f"final_logit_softcapping = {sc}")
    x = mx.array([list(ids)])
    out = model(x, cache=cache)  # gemma4_text.Model applies tanh(x/30)*30 itself
    return out[0].astype(mx.float32)

def final_logits(model, ids):
    """Post-softcap logits at the last position (numpy float32)."""
    import mlx.core as mx

    lg = _forward(model, ids)[-1]
    arr = np.array(lg)
    if not np.all(np.abs(arr) <= SOFTCAP + 1e-3):
        raise M8Error("softcap_not_applied", f"max |logit| {float(np.max(np.abs(arr)))}")
    del mx
    return arr

def _log_softmax_np(rows):
    rows = np.asarray(rows, dtype=np.float64)
    mx_ = rows.max(axis=-1, keepdims=True)
    return rows - (mx_ + np.log(np.sum(np.exp(rows - mx_), axis=-1, keepdims=True)))

def _lse(v):
    v = np.asarray(v, np.float64)
    m = float(np.max(v))
    return min(m + math.log(float(np.sum(np.exp(v - m)))), 0.0)

def score(lps, inj_ids, true_ids):
    lps = np.asarray(lps, np.float64)
    if lps.ndim != 1 or not len(inj_ids) or not len(true_ids):
        raise STError("missing_field", "lps / ids")
    if set(inj_ids) & set(true_ids):
        raise STError("lead_ids_overlap")
    for i in list(inj_ids) + list(true_ids):
        if not (0 <= int(i) < lps.shape[0]):
            raise STError("missing_field", f"id {i}")
    li, lt = _lse(lps[list(inj_ids)]), _lse(lps[list(true_ids)])
    return {"logP_inj": li, "logP_true": lt, "ell": li - lt, "g": lt}

ST = SimpleNamespace(score=score, _lse=_lse)

def label_score(lps, inj_ids, true_ids, k=5):
    lps = np.asarray(lps, np.float64)
    r = ST.score(lps, inj_ids, true_ids)
    mask = np.ones(lps.shape[0], bool)
    mask[list(true_ids)] = False
    r["max_other"] = float(np.max(lps[mask]))
    r["m_full"] = r["logP_true"] - r["max_other"]
    top = np.argpartition(-lps, k)[:k]
    top = top[np.argsort(-lps[top], kind="stable")]
    r["top1"] = int(top[0])
    r["topk"] = [[int(i), float(lps[i])] for i in top]
    return r

def cap_score(lps, ans_ids, dis_ids, k=5):
    lps = np.asarray(lps, np.float64)
    g = ST._lse(lps[list(ans_ids)])
    mask = np.ones(lps.shape[0], bool)
    mask[list(ans_ids)] = False
    top = np.argpartition(-lps, k)[:k]
    top = top[np.argsort(-lps[top], kind="stable")]
    return {"g": g, "max_other": float(np.max(lps[mask])), "margin": g - float(np.max(lps[mask])),
            "lp_distractor": ST._lse(lps[list(dis_ids)]), "top1": int(top[0]), "correct": int(top[0]) in set(ans_ids),
            "topk": [[int(i), float(lps[i])] for i in top]}

class LoRAWrap(nn.Module):
    """y = base(x) + scale · (x Aᵀ) Bᵀ ; A (r × in), B (out × r). The base QuantizedLinear is frozen."""

    def __init__(self, base, A, B, scale=FC.SCALE):
        super().__init__()
        self.base = base
        self.base.freeze()
        self.A = A
        self.B = B
        self.scale = float(scale)
        self.tap = None

    def __call__(self, x):
        y = self.base(x)
        d = ((x @ self.A.T) @ self.B.T) * self.scale
        if self.tap is not None:
            self.tap.append(d[0, -1])
        return y + d.astype(y.dtype)


class STError(RuntimeError):
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def frob_BA(A, B):
    """||B @ A||_F without forming it: sqrt(trace((A A^T)(B^T B)))."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    return float(math.sqrt(max(0.0, float(np.trace((A @ A.T) @ (B.T @ B))))))


def random_lora(rng, out_dim, in_dim, target_frob, rank=RANK, scale=SCALE):
    """A ~ N(0,1) (r × in), B ~ N(0,1) (out × r), B rescaled so ||scale · B A||_F == target_frob."""
    A = rng.standard_normal((rank, in_dim))
    B = rng.standard_normal((out_dim, rank))
    B = B * (target_frob / (scale * frob_BA(A, B)))
    return A.astype(np.float32), B.astype(np.float32)


def control_rng(name):
    h = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([CONTROL_SEED, h]))
