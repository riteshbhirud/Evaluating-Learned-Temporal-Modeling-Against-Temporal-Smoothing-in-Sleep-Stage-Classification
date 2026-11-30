"""Shared data loading, splits, smoothing/HMM decoding and error-stratification helpers."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "outputs/prep"
STAGES = ("W", "N1", "N2", "N3", "REM")
C = 5
SPLIT_SEED = 42
N_FOLDS = 10
N_VAL = 7
MAX_L = 21


def load_bundle(signal=True):
    d = {k: np.load(PREP / f"{k}.npy", mmap_mode="r" if k == "signal" else None)
         for k in (["signal"] if signal else []) + ["labels", "orig_idx", "rec_id", "segment_id"]}
    d["meta"] = json.load(open(PREP / "meta.json"))
    d["labels"] = d["labels"].astype(np.int64)
    subj = sorted({m["subject"] for m in d["meta"]})
    s_index = {s: i for i, s in enumerate(subj)}
    d["subjects"] = subj
    d["subj_id"] = np.array([s_index[m["subject"]] for m in d["meta"]])[d["rec_id"]]
    d["age"] = np.array([next(m["age"] for m in d["meta"] if m["subject"] == s) for s in subj])
    return d


def splits(subjects):
    """10 subject-wise folds. Each fold: test ~8 subjects, 7 validation, remaining train."""
    order = np.random.default_rng(SPLIT_SEED).permutation(len(subjects))
    folds = np.array_split(order, N_FOLDS)
    out = []
    for f, test in enumerate(folds):
        rest = np.random.default_rng(SPLIT_SEED + 100 + f).permutation(np.setdiff1d(order, test))
        out.append(dict(test=np.sort(test), val=np.sort(rest[:N_VAL]), train=rest[N_VAL:]))
    return out


def window_index(segment_id, L=MAX_L):
    """(N, L) neighbour indices; edge epochs repeated at segment boundaries (never crosses a gap/recording)."""
    n = len(segment_id); r = L // 2
    starts = np.r_[0, np.flatnonzero(np.diff(segment_id)) + 1]
    ends = np.r_[starts[1:], n] - 1
    s = np.repeat(starts, ends - starts + 1); e = np.repeat(ends, ends - starts + 1)
    idx = np.arange(n)[:, None] + np.arange(-r, r + 1)[None]
    return np.clip(idx, s[:, None], e[:, None])


def segment_bounds(seg):
    """Start/stop of contiguous runs in a (sub)array of segment ids."""
    b = np.flatnonzero(np.diff(seg)) + 1
    return list(zip(np.r_[0, b], np.r_[b, len(seg)]))


def majority(pred, seg, w):
    r = w // 2; out = pred.copy()
    for a, b in segment_bounds(seg):
        p = pred[a:b]
        for i in range(b - a):
            c = np.bincount(p[max(0, i - r):i + r + 1], minlength=C)
            out[a + i] = p[i] if c[p[i]] == c.max() else c.argmax()
    return out


def hmm_params(labels, seg, alpha=0.1):
    prior = np.bincount(labels, minlength=C).astype(float); prior /= prior.sum()
    T = np.full((C, C), alpha); init = np.full(C, alpha)
    for a, b in segment_bounds(seg):
        np.add.at(T, (labels[a:b - 1], labels[a + 1:b]), 1); init[labels[a]] += 1
    return prior, T / T.sum(1, keepdims=True), init / init.sum()


def viterbi(logp, seg, prior, T, beta=1.0, alpha=1.0):
    """logp: (N,5) log-softmax. Emission = beta * (log p - alpha * log prior). Initial state = class prior."""
    em = beta * (logp - alpha * np.log(prior)); lT = np.log(T); out = np.empty(len(logp), np.int64)
    for a, b in segment_bounds(seg):
        s = np.log(prior) + em[a]; bp = np.zeros((b - a, C), np.int64)
        for t in range(1, b - a):
            m = s[:, None] + lT
            bp[t] = m.argmax(0); s = m[bp[t], range(C)] + em[a + t]
        k = s.argmax(); out[b - 1] = k
        for t in range(b - a - 1, 0, -1):
            k = bp[t, k]; out[a + t - 1] = k
    return out


def transition_info(y, seg):
    """Symmetric distance to nearest true transition (0 = epoch touching a boundary), signed offset
    (+0,+1.. after a transition; -1,-2.. before) and bout length. No transition in segment -> inf."""
    n = len(y); dist = np.full(n, np.inf); after = np.full(n, np.inf); before = np.full(n, np.inf)
    blen = np.zeros(n, int); bid = np.zeros(n, int); k = 0
    for a, b in segment_bounds(seg):
        ch = np.flatnonzero(y[a + 1:b] != y[a:b - 1]) + a + 1
        for i in range(a, b):
            j = np.searchsorted(ch, i, side="right")
            if j: after[i] = i - ch[j - 1]            # 0 = first epoch of new stage
            if j < len(ch): before[i] = ch[j] - i - 1  # 0 = last epoch of old stage
        for s, e in zip(np.r_[a, ch], np.r_[ch, b]):
            blen[s:e] = e - s; bid[s:e] = k; k += 1
    return dict(dist=np.minimum(after, before), after=after, before=before, blen=blen, bid=bid)


def posterior_decode(logp, seg, prior, T, beta=1.0, alpha=1.0):
    """Forward-backward marginal argmax (minimises expected per-epoch error rather than path error)."""
    em = np.exp(np.clip(beta * (logp - alpha * np.log(prior)), -60, 60)); out = np.empty(len(logp), np.int64)
    for a, b in segment_bounds(seg):
        n = b - a; f = np.empty((n, C)); g = np.ones((n, C))
        f[0] = prior * em[a]; f[0] /= f[0].sum()
        for t in range(1, n):
            f[t] = (f[t - 1] @ T) * em[a + t]; f[t] /= f[t].sum()
        for t in range(n - 2, -1, -1):
            g[t] = T @ (em[a + t + 1] * g[t + 1]); g[t] /= g[t].sum()
        out[a:b] = (f * g).argmax(1)
    return out
