"""Closes remaining proposal items: per-subject per-class F1, tests on stratified metrics, all-method plots.
All tests here are EXPLORATORY (written after the pooled results were seen); Holm correction within each metric."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, kruskal
sys.path.insert(0, str(Path(__file__).parent))
from common import *
from evaluate import cm_f1, holm
import figures as F
import matplotlib.pyplot as plt

R = ROOT / "results/main"; out = R / "figures"
z = np.load(R / "predictions.npz"); d = load_bundle(False); y, seg, sid, rid, oi = z["y"], d["segment_id"], d["subj_id"], d["rec_id"], d["orig_idx"]
assert (y == d["labels"]).all()
get = lambda m: z[m.replace("+", "_PLUS_")]
names = [k.replace("_PLUS_", "+") for k in z.files if k != "y"]
S = len(d["subjects"]); age = d["age"]
cms = lambda m: np.stack([np.bincount(sid * 25 + y * 5 + p, minlength=S * 25).reshape(S, 5, 5) for p in get(m)]).astype(float)
CM = {m: cms(m) for m in names}; present = CM["cnn"][0].sum(-1) > 0

# 1. per-subject, all five classes (blank = stage absent from that subject's truth)
rows = []
for m in names:
    f = cm_f1(CM[m]).mean(0)
    for s in range(S): rows.append(dict(method=m, subject=d["subjects"][s], age=int(age[s]), **{f"f1_{c}": f[s, i] if present[s, i] else np.nan for i, c in enumerate(STAGES)}))
pc = pd.DataFrame(rows); pc.to_csv(R / "per_subject_class_f1.csv", index=False)
# consistency with the main evaluation
ps = pd.read_csv(R / "per_subject_metrics.csv"); chk = pc.merge(ps[["method", "subject", "mf1"]], on=["method", "subject"])
print("max |macro-F1 difference| vs evaluate.py:", float(np.abs(chk[[f"f1_{c}" for c in STAGES]].mean(axis=1) - chk.mf1).max()))

# 2. stratified per-subject metrics + paired tests
I = transition_info(y, seg); dist, blen = I["dist"], I["blen"]
cut = np.r_[0, np.flatnonzero(np.diff(I["bid"])) + 1]; bs, by, bl = sid[cut], y[cut], blen[cut]
def per_subject(m):
    ok = (get(m) == y).mean(0); hit = np.stack([np.maximum.reduceat((p == y).astype(int), cut) for p in get(m)]).mean(0)
    mean = lambda v, sel, g: np.array([v[sel & (g == s)].mean() if (sel & (g == s)).any() else np.nan for s in range(S)])
    return dict(error_dist0=1 - mean(ok, dist == 0, sid), error_dist1=1 - mean(ok, dist == 1, sid), error_dist2_4=1 - mean(ok, (dist >= 2) & (dist <= 4), sid),
                error_dist5plus=1 - mean(ok, dist >= 5, sid), recall_bout1=mean(ok, blen == 1, sid), recall_bout1_3=mean(ok, blen <= 3, sid),
                short_wake_bouts_detected=mean(hit, (by == 0) & (bl <= 3), bs), f1_N1=np.where(present[:, 1], cm_f1(CM[m]).mean(0)[:, 1], np.nan))
core = ["cnn", "majority_3", "majority_5", "majority_9", "hmm", "hmm_strong", "random_feat_L11", "bilstm_soft_L11", "transformer_soft_L11", "bilstm_feat_L11", "transformer_feat_L11"]
PS = {m: per_subject(m) for m in core}
pairs = [("hmm", "cnn"), ("hmm_strong", "cnn"), ("majority_5", "cnn"), ("bilstm_feat_L11", "cnn"), ("transformer_feat_L11", "cnn"), ("bilstm_feat_L11", "hmm"), ("transformer_feat_L11", "hmm"),
         ("bilstm_feat_L11", "hmm_strong"), ("transformer_feat_L11", "hmm_strong"), ("bilstm_feat_L11", "bilstm_soft_L11"), ("transformer_feat_L11", "random_feat_L11")]
rng = np.random.default_rng(0); rows = []
for k in PS["cnn"]:
    grp = []
    for a, b in pairs:
        df = PS[a][k] - PS[b][k]; df = df[np.isfinite(df)]; bt = np.array([df[rng.integers(0, len(df), len(df))].mean() for _ in range(5000)])
        grp.append(dict(metric=k, candidate=a, reference=b, n=len(df), mean_diff=df.mean(), ci_lo=np.percentile(bt, 2.5), ci_hi=np.percentile(bt, 97.5), p=wilcoxon(df).pvalue))
    for r, h in zip(grp, holm(np.array([g["p"] for g in grp]))): r["holm_p"] = h
    rows += grp
st = pd.DataFrame(rows); st.to_csv(R / "stratified_tests.csv", index=False)
# 3. age: does the gain over the CNN / HMM depend on age?
mf = ps.pivot(index="subject", columns="method", values="mf1").loc[d["subjects"]]; g3 = np.digitize(age, np.quantile(age, [1/3, 2/3]), right=True); rows = []
for a, b in [("cnn", None), ("hmm", "cnn"), ("hmm_strong", "cnn"), ("bilstm_feat_L11", "cnn"), ("transformer_feat_L11", "cnn"), ("bilstm_feat_L11", "hmm"), ("bilstm_feat_L11", "hmm_strong"), ("transformer_feat_L11", "hmm")]:
    v = (mf[a] - mf[b] if b else mf[a]).to_numpy(); rho, p = spearmanr(age, v)
    r = dict(quantity=f"{a} minus {b}" if b else f"{a} macro-F1", spearman_rho_age=rho, spearman_p=p, kruskal_p=kruskal(*[v[g3 == i] for i in range(3)]).pvalue)
    for i, l in enumerate(("younger", "middle", "older")):
        w = v[g3 == i]; bt = [w[rng.integers(0, len(w), len(w))].mean() for _ in range(5000)]; r |= {l: w.mean(), f"{l}_lo": np.percentile(bt, 2.5), f"{l}_hi": np.percentile(bt, 97.5)}
    rows.append(r)
ag = pd.DataFrame(rows); ag.to_csv(R / "age_tests.csv", index=False)

# 4. confusion matrices and hypnograms for every compared method (L=11 for learned)
ALL = ["cnn", "majority_3", "majority_5", "majority_9", "hmm", "hmm_strong", "random_feat_L11", "bilstm_soft_L11", "transformer_soft_L11", "bilstm_feat_L11", "transformer_feat_L11", "bilstm_feat_L11+hmm", "transformer_feat_L11+hmm"]
NM = dict(zip(ALL, ["Epoch CNN", "Majority 3", "Majority 5", "Majority 9", "HMM", "HMM (strong)", "Random Transf.", "BiLSTM (prob.)", "Transf. (prob.)", "BiLSTM (feat.)", "Transf. (feat.)", "BiLSTM+HMM", "Transf.+HMM"]))
cmap = F.LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#0f4a96"])
fig, ax = plt.subplots(3, 5, figsize=(10.5, 6.6))
for x, m in zip(ax.flat, ALL):
    M = CM[m].mean(0).sum(0); M = M / M.sum(1, keepdims=True); x.imshow(M, cmap=cmap, vmin=0, vmax=1); x.grid(False); x.set_title(NM[m], fontsize=8, loc="left")
    for i in range(5):
        for j in range(5): x.text(j, i, f"{M[i, j]*100:.0f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > .55 else F.INK)
    x.set_xticks(range(5), STAGES, fontsize=6); x.set_yticks(range(5), STAGES, fontsize=6)
for x in ax.flat[len(ALL):]: x.axis("off")
F.save(fig, out, "fig_confusions_all")
order = [0, 4, 1, 2, 3]; pos = np.array([-order.index(c) for c in range(5)])
def hyp(r, lo, hi, fn, title, w=7.2, mark=None):
    sel = np.flatnonzero(rid == r); t = (oi[sel] - oi[sel][0]) / 120; k = (t >= lo) & (t <= hi); sel, t = sel[k], t[k]
    fig, ax = plt.subplots(len(ALL) + 1, 1, figsize=(w, .62 * (len(ALL) + 1)), sharex=True)
    gi = np.flatnonzero(np.diff(oi[sel]) > 1) + 1
    for x, (lab, v) in zip(ax, [("True", y)] + [(NM[m], get(m)[0]) for m in ALL]):
        c = F.INK if lab == "True" else "#257de0"; x.step(np.insert(t, gi, np.nan), np.insert(pos[v[sel]].astype(float), gi, np.nan), where="post", color=c, lw=.9)
        bad = v[sel] != y[sel]
        if lab != "True": x.plot(t[bad], np.full(bad.sum(), -4.7), "|", color="#ec4647", ms=3)
        if mark: x.axvspan(*mark, color="#f2a600", alpha=.25, lw=0)
        x.set_ylim(-5.2, .6); x.set_yticks([0, -1, -2, -3, -4], [STAGES[c] for c in order], fontsize=4.5); x.grid(axis="y", lw=.3); x.text(1.005, .5, lab, transform=x.transAxes, fontsize=7, va="center")
    ax[0].set_title(title, fontsize=8, loc="left"); ax[-1].set_xlabel("Hours (red ticks: errors)"); F.save(fig, out, fn)
med = sorted(range(len(d["meta"])), key=lambda r: (get("cnn")[0][rid == r] == y[rid == r]).mean())[len(d["meta"]) // 2]
hyp(med, 0, 99, "fig_hypnogram_all_methods", f"{d['meta'][med]['key']} (median CNN accuracy), seed 0")
# rule: first true wake bout of 1-3 epochs (flanked by >=6 non-wake epochs each side) that CNN and BiLSTM detect but HMM and majority-5 miss entirely
end = np.r_[cut[1:], len(y)]; ex = None
for a, b in zip(cut, end):
    if y[a] == 0 and b - a <= 3 and a >= 6 and b + 6 <= len(y) and seg[a - 6] == seg[b + 5] and (y[a-6:a] != 0).all() and (y[b:b+6] != 0).all():
        g = lambda m: (get(m)[0][a:b] == 0).any()
        if g("cnn") and g("bilstm_feat_L11") and not g("hmm") and not g("majority_5"): ex = (a, b); break
print("awakening example:", ex)
if ex:
    a, b = ex; r = rid[a]; t0 = oi[rid == r][0]; h = (oi[a] - t0) / 120; e = (oi[b - 1] + 1 - t0) / 120
    hyp(r, h - .35, e + .35, "fig_awakening_smoothed_away", f"{d['meta'][r]['key']}: true awakening of {b-a} epoch(s) (shaded), chosen as first match to a fixed rule", mark=(h, e))
pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30); print(st.round(4).to_string()); print(ag.round(3).to_string())
