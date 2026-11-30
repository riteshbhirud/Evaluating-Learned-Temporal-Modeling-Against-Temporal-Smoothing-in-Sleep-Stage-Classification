"""Pool all folds, decode smoothing/HMM baselines, compute every metric in the proposal.

Conventions
- Pooled metrics: all test epochs of all 78 subjects; seed-trained heads are averaged over seeds.
- Per-subject macro-F1: mean F1 over the stages present in that subject's ground truth (both nights merged).
- Distance to transition is symmetric: 0 = epoch on either side of a boundary.
- Primary comparisons are fixed in advance (L=11); Holm correction within that family.
"""
from __future__ import annotations
import argparse, csv, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).parent))
from common import *

BETAS = (0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0)


def cm_f1(cm):
    """Per-class F1 from confusion matrices (..., 5, 5), rows = truth."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1); d = cm.sum(-1) + cm.sum(-2)
    return np.divide(2 * tp, d, out=np.zeros(tp.shape), where=d > 0)


def cm_stats(cm):
    f = cm_f1(cm); n = cm.sum((-1, -2)); acc = np.trace(cm, axis1=-2, axis2=-1) / n
    pe = (cm.sum(-1) * cm.sum(-2)).sum(-1) / n**2
    return dict(acc=acc, kappa=(acc - pe) / (1 - pe), mf1=f.mean(-1), **{f"f1_{s}": f[..., i] for i, s in enumerate(STAGES)})


def decode_fold(fold, run_dir):
    d = load_bundle(signal=False); seg = d["segment_id"]; y = d["labels"]; fd = Path(run_dir) / f"fold_{fold:02d}"
    subj = json.load(open(fd / "subjects.json")); ids = {s: i for i, s in enumerate(d["subjects"])}
    sp = splits(d["subjects"])[fold]; assert sorted(ids[s] for s in subj["test"]) == sorted(sp["test"])
    cn = np.load(fd / "cnn_logp.npz"); it, iv = cn["test_idx"], cn["val_idx"]
    assert set(d["subj_id"][it]) == set(sp["test"]) and set(d["subj_id"][iv]) == set(sp["val"])
    tr = np.flatnonzero(np.isin(d["subj_id"], [ids[s] for s in subj["all_train"]]))
    prior, T, _ = hmm_params(y[tr], seg[tr])
    P = {}; extra = {}
    base = cn["test"].argmax(1); P["cnn"] = [base]
    for w in (3, 5, 9): P[f"majority_{w}"] = [majority(base, seg[it], w)]
    P["hmm"] = [viterbi(cn["test"], seg[it], prior, T)]
    val = [cm_stats(np.bincount(y[iv] * 5 + viterbi(cn["val"], seg[iv], prior, T, b), minlength=25).reshape(5, 5))["mf1"] for b in BETAS]
    b = BETAS[int(np.argmax(val))]; P["hmm_tuned"] = [viterbi(cn["test"], seg[it], prior, T, b)]; extra["beta"] = b
    # stronger HMM: prior exponent, emission scale and decoding rule chosen on VALIDATION subjects only
    grid = [(dec, al, be) for dec in (viterbi, posterior_decode) for al in (0.0, 0.25, 0.5, 0.75, 1.0) for be in (0.4, 0.7, 1.0, 1.5, 2.5, 4.0, 6.0)]
    sc = [cm_stats(np.bincount(y[iv] * 5 + dec(cn["val"], seg[iv], prior, T, be, al), minlength=25).reshape(5, 5))["mf1"] for dec, al, be in grid]
    dec, al, be = grid[int(np.argmax(sc))]
    P["hmm_strong"] = [dec(cn["test"], seg[it], prior, T, be, al)]; extra["strong"] = (dec.__name__, al, be)
    infos = [dict(json.load(open(fd / "cnn_info.json")), fold=fold)]
    files = sorted(fd.glob("*_s[0-9].npz"))
    for f in files:
        m = re.match(r"(.+)_s(\d)$", f.stem); z = np.load(f); infos.append(dict(json.loads(str(z["info"])), fold=fold))
        P.setdefault(m[1], []).append(z["test"].argmax(1))
        P.setdefault(m[1] + "+hmm", []).append(viterbi(z["test"], seg[it], prior, T))
    return it, P, extra, infos


def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="outputs/runs/main"); ap.add_argument("--out", default="results/main")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS))); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    d = load_bundle(signal=False); y, seg, sid, rid = d["labels"], d["segment_id"], d["subj_id"], d["rec_id"]; N = len(y)
    with ProcessPoolExecutor(a.workers) as ex: res = list(ex.map(partial(decode_fold, run_dir=ROOT / a.run), a.folds))
    names = list(res[0][1]); nseed = {m: len(res[0][1][m]) for m in names}
    for r in res: assert {m: len(v) for m, v in r[1].items()} == nseed, "missing runs"
    pred = {m: np.full((nseed[m], N), -1, np.int8) for m in names}
    for it, P, _, _ in res:
        for m in names:
            for s in range(nseed[m]): pred[m][s, it] = P[m][s]
    use = np.concatenate([r[0] for r in res]); mask = np.zeros(N, bool); mask[use] = True
    assert len(use) == len(set(use)); full = list(a.folds) == list(range(N_FOLDS))
    if full: assert mask.all()
    np.savez_compressed(out / "predictions.npz", y=y, **{m.replace("+", "_PLUS_"): p for m, p in pred.items()})
    write(out / "training_log.csv", [{k: v for k, v in i.items() if k != "history"} for r in res for i in r[3]])
    print("HMM tuned beta per fold:", [r[2]["beta"] for r in res])
    print("Strong HMM (decoder, prior exponent, beta) per fold:", [r[2]["strong"] for r in res])

    subs = np.unique(sid[mask]); nS = len(subs); S = len(d["subjects"])
    def subj_cm(p):  # (seeds, subjects, 5, 5)
        return np.stack([np.bincount(sid[mask] * 25 + y[mask] * 5 + q[mask], minlength=S * 25).reshape(S, 5, 5)[subs] for q in p]).astype(float)
    cms = {m: subj_cm(pred[m]) for m in names}

    # ---- pooled and per-subject metrics
    present = cms["cnn"][0].sum(-1) > 0   # (subjects, 5) stage present in truth
    persub = {}
    rows = []
    for m in names:
        st = cm_stats(cms[m].sum(1)); f = cm_f1(cms[m])
        ms = (f * present).sum(-1) / present.sum(-1)
        persub[m] = dict(mf1=ms.mean(0), acc=cm_stats(cms[m])["acc"].mean(0), kappa=np.nan_to_num(cm_stats(cms[m])["kappa"]).mean(0),
                         f1_N1=np.where(present[:, 1], f[..., 1].mean(0), np.nan))
        rows.append(dict(method=m, seeds=nseed[m], **{k: v.mean() for k, v in st.items()}, mf1_seed_sd=st["mf1"].std(ddof=1) if nseed[m] > 1 else 0.0,
                         subj_mf1_mean=persub[m]["mf1"].mean(), subj_mf1_sd=persub[m]["mf1"].std(ddof=1), subj_kappa_mean=persub[m]["kappa"].mean(), subj_acc_mean=persub[m]["acc"].mean()))
    write(out / "pooled_metrics.csv", rows)
    write(out / "per_subject_metrics.csv", [dict(method=m, subject=d["subjects"][s], age=int(d["age"][s]), **{k: v[i] for k, v in persub[m].items()}) for m in names for i, s in enumerate(subs)])

    # ---- paired tests + subject bootstrap
    pooled = lambda m, idx: cm_f1(cms[m][:, idx].sum(1)).mean(-1).mean(0)
    rng = np.random.default_rng(0); B = [rng.integers(0, nS, nS) for _ in range(2000)]
    L = 11
    primary = [("hmm", "cnn"), (f"bilstm_feat_L{L}", "cnn"), (f"transformer_feat_L{L}", "cnn"),
               (f"bilstm_feat_L{L}", "hmm"), (f"transformer_feat_L{L}", "hmm"),
               (f"bilstm_feat_L{L}", f"bilstm_feat_L1"), (f"transformer_feat_L{L}", f"transformer_feat_L1"),
               (f"bilstm_feat_L{L}", f"bilstm_soft_L{L}"), (f"transformer_feat_L{L}", f"transformer_soft_L{L}"),
               (f"transformer_feat_L{L}", f"random_feat_L{L}"), (f"random_feat_L{L}", "hmm")]
    primary = [(x, z) for x, z in primary if x in pred and z in pred]
    secondary = [(m, "cnn") for m in names if m != "cnn"] + [(m, "hmm") for m in names if m not in ("cnn", "hmm")] + \
                [(m, h) for h in ("hmm_tuned", "hmm_strong") for m in names if re.match(r"(bilstm|transformer)_(feat|soft)_L\d+$", m)] + \
                [(m + "+hmm", m) for m in names if m + "+hmm" in pred]
    def compare(pairs, family):
        R = []
        for x, z in pairs:
            df = persub[x]["mf1"] - persub[z]["mf1"]
            p = wilcoxon(df).pvalue if np.any(df != 0) else 1.0
            boot = np.array([pooled(x, b) - pooled(z, b) for b in B])
            R.append(dict(family=family, candidate=x, reference=z, pooled_mf1_diff=pooled(x, np.arange(nS)) - pooled(z, np.arange(nS)),
                          ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), subj_mf1_diff_mean=df.mean(), subj_mf1_diff_median=np.median(df),
                          n_subj_better=int((df > 0).sum()), n_subjects=nS, wilcoxon_p=p))
        for r, h in zip(R, holm(np.array([r["wilcoxon_p"] for r in R]))): r["holm_p"] = h
        return R
    write(out / "paired_tests.csv", compare(primary, "primary") + compare(secondary, "exploratory"))

    # ---- fraction of learned gain recovered by HMM (and by others)
    rows = []
    for m in names:
        if not re.match(r"(bilstm|transformer)_(feat|soft)_L\d+$", m): continue
        for h in ("hmm", "hmm_tuned", "hmm_strong", "majority_5"):
            g = lambda b: (pooled(h, b) - pooled("cnn", b), pooled(m, b) - pooled("cnn", b))
            n0, d0 = g(np.arange(nS)); bt = np.array([g(b) for b in B[:1000]]); r = bt[:, 0] / bt[:, 1]
            rows.append(dict(learned=m, smoother=h, smoother_gain=n0, learned_gain=d0, fraction=n0 / d0, frac_lo=np.percentile(r, 2.5), frac_hi=np.percentile(r, 97.5),
                             p_learned_gain_nonpos=float((bt[:, 1] <= 0).mean())))
    write(out / "hmm_gain_fraction.csv", rows)

    # ---- transitions, bouts, rates
    info = transition_info(y, seg); dist, aft, bef, blen, bid = (info[k] for k in ("dist", "after", "before", "blen", "bid"))
    bins = [("0", dist == 0), ("1", dist == 1), ("2-4", (dist >= 2) & (dist <= 4)), ("5+", dist >= 5)]
    err = {m: (pred[m] != y).mean(0) for m in names}
    write(out / "transition_distance.csv", [dict(method=m, distance=k, n=int((b & mask).sum()), error=err[m][b & mask].mean(),
          macro_recall=np.mean([1 - err[m][b & mask & (y == c)].mean() for c in range(5)])) for m in names for k, b in bins])
    rows = []
    for m in names:
        for off in range(-5, 5):  # -1 = last epoch before boundary, 0 = first epoch of new stage
            sel = mask & ((aft == off) if off >= 0 else (bef == -off - 1))
            rows.append(dict(method=m, offset=off, n=int(sel.sum()), error=err[m][sel].mean()))
    write(out / "signed_transition_profile.csv", rows)
    # recall on bouts by length and class (epoch-level) and bout detection (>=1 epoch correct)
    rows = []
    for m in names:
        ok = (pred[m] == y).mean(0); anyok = np.stack([np.maximum.reduceat((p == y).astype(int), np.r_[0, np.flatnonzero(np.diff(bid)) + 1]) for p in pred[m]]).mean(0)
        bl = blen[np.r_[0, np.flatnonzero(np.diff(bid)) + 1]]; by = y[np.r_[0, np.flatnonzero(np.diff(bid)) + 1]]; bm = mask[np.r_[0, np.flatnonzero(np.diff(bid)) + 1]]
        for lab, lo, hi in (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("1-3", 1, 3), ("4+", 4, 10**9)):
            e = mask & (blen >= lo) & (blen <= hi); b = bm & (bl >= lo) & (bl <= hi); r = {}
            for c, s in enumerate(STAGES): r[f"recall_{s}"] = ok[e & (y == c)].mean() if (e & (y == c)).any() else np.nan
            rows.append(dict(method=m, bout_len=lab, n_epochs=int(e.sum()), n_bouts=int(b.sum()), epoch_recall=ok[e].mean(),
                             macro_recall=np.nanmean([r[f"recall_{s}"] for s in STAGES]), bout_detected=anyok[b].mean(),
                             wake_bout_detected=anyok[b & (by == 0)].mean(), **r))
    write(out / "bout_recall.csv", rows)
    hrs = np.array([mask[sid == s].sum() / 120 for s in subs])
    within = (seg[1:] == seg[:-1]) & mask[1:] & mask[:-1]
    nt = lambda p: np.array([((p[1:] != p[:-1]) & within & (sid[1:] == s)).sum() for s in subs])
    ty = nt(y); rows = []
    for m in names:
        tp = np.mean([nt(p) for p in pred[m]], 0)
        rows.append(dict(method=m, true_per_hour=ty.sum() / hrs.sum(), pred_per_hour=tp.sum() / hrs.sum(), subj_bias_mean=((tp - ty) / hrs).mean(), subj_abs_bias_mean=np.abs((tp - ty) / hrs).mean()))
    write(out / "transition_rates.csv", rows)

    # ---- age tertiles (by subject)
    q = np.quantile(d["age"][subs], [1 / 3, 2 / 3]); grp = np.digitize(d["age"][subs], q, right=True); rows = []
    for g, lab in enumerate(("younger", "middle", "older")):
        sel = np.flatnonzero(grp == g)
        for m in names:
            st = cm_stats(cms[m][:, sel].sum(1))
            rows.append(dict(age_group=lab, age_min=int(d["age"][subs][sel].min()), age_max=int(d["age"][subs][sel].max()), n_subjects=len(sel), method=m,
                             **{k: v.mean() for k, v in st.items()}, subj_mf1_mean=persub[m]["mf1"][sel].mean(), gain_vs_cnn_subj=(persub[m]["mf1"] - persub["cnn"]["mf1"])[sel].mean()))
    write(out / "age_groups.csv", rows)

    # ---- confusion matrices
    write(out / "confusions.csv", [dict(method=m, true=STAGES[i], **{f"pred_{STAGES[j]}": cms[m].sum(1).mean(0)[i, j] for j in range(5)}) for m in names for i in range(5)])
    print("epochs", int(mask.sum()), "subjects", nS, "methods", len(names), "->", out)


if __name__ == "__main__":
    main()
