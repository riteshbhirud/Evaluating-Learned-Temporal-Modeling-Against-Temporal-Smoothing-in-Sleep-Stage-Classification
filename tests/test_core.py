import sys, itertools; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from common import *

def test_viterbi_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(10):
        lp = np.log(rng.dirichlet(np.ones(5), 5)); T = rng.dirichlet(np.ones(5), 5); pr = rng.dirichlet(np.ones(5)); seg = np.zeros(5, int)
        em = lp - np.log(pr)
        best = max(itertools.product(range(5), repeat=5), key=lambda s: np.log(pr[s[0]]) + em[0, s[0]] + sum(np.log(T[s[t-1], s[t]]) + em[t, s[t]] for t in range(1, 5)))
        assert tuple(viterbi(lp, seg, pr, T)) == best

def test_segments_independent():
    rng = np.random.default_rng(1); lp = np.log(rng.dirichlet(np.ones(5), 20)); T = rng.dirichlet(np.ones(5), 5); pr = np.full(5, .2); seg = np.repeat([0, 1], 10)
    v = viterbi(lp, seg, pr, T)
    assert (v[:10] == viterbi(lp[:10], seg[:10], pr, T)).all() and (v[10:] == viterbi(lp[10:], seg[10:], pr, T)).all()
    w = window_index(seg, 5); assert w[:10].max() == 9 and w[10:].min() == 10 and (w[:, 2] == np.arange(20)).all()

def test_majority():
    p = np.array([0, 0, 1, 0, 0, 2, 2, 2]); assert (majority(p, np.zeros(8, int), 3) == [0, 0, 0, 0, 0, 2, 2, 2]).all()
    assert (majority(np.array([0, 1]), np.array([0, 1]), 9) == [0, 1]).all()

def test_transition_info():
    y = np.array([0, 0, 0, 1, 1, 2, 2, 2]); i = transition_info(y, np.zeros(8, int))
    assert (i["dist"] == [2, 1, 0, 0, 0, 0, 1, 2]).all() and (i["blen"] == [3, 3, 3, 2, 2, 3, 3, 3]).all()
    assert np.isinf(transition_info(np.zeros(4, int), np.zeros(4, int))["dist"]).all()

def test_splits():
    sp = splits(list(range(78))); assert sorted(np.concatenate([s["test"] for s in sp])) == list(range(78))
    for s in sp:
        sets = [set(s[k]) for k in ("train", "val", "test")]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]) and len(set.union(*sets)) == 78

def test_hmm_counts_skip_gaps():
    _, T, _ = hmm_params(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), alpha=1e-9); assert T[0, 1] < 1e-6

def test_posterior_matches_bruteforce():
    rng = np.random.default_rng(3)
    lp = np.log(rng.dirichlet(np.ones(5), 4)); T = rng.dirichlet(np.ones(5), 5); pr = rng.dirichlet(np.ones(5)); em = np.exp(lp) / pr
    marg = np.zeros((4, 5))
    for s in itertools.product(range(5), repeat=4):
        w = pr[s[0]] * em[0, s[0]] * np.prod([T[s[t-1], s[t]] * em[t, s[t]] for t in range(1, 4)])
        for t in range(4): marg[t, s[t]] += w
    assert (posterior_decode(lp, np.zeros(4, int), pr, T) == marg.argmax(1)).all()
