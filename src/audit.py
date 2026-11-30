"""Independent audit: raw fold files + sklearn only (does not import evaluate.py or common.py)."""
import json, glob, re, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score
from scipy.stats import wilcoxon
P = Path("outputs/prep"); y = np.load(P/"labels.npy").astype(int); rid = np.load(P/"rec_id.npy"); meta = json.load(open(P/"meta.json"))
sub = np.array([m["subject"] for m in meta])[rid]; N = len(y)
print("epochs", N, "recordings", len(meta), "subjects", len(set(sub)), "classes", dict(zip("W N1 N2 N3 REM".split(), np.bincount(y))), "pct", (np.bincount(y)/N*100).round(1))
nights = pd.Series([m["subject"] for m in meta]).value_counts(); print("nights/subject", nights.value_counts().to_dict(), "ages", min(m["age"] for m in meta), max(m["age"] for m in meta))
print("subjects lacking a stage:", {s: sum((y[sub == u] == i).sum() == 0 for u in set(sub)) for i, s in enumerate("W N1 N2 N3 REM".split())})
for prot, heads in (("main", 75), ("disjoint", 10)):
    seen = []; sizes = []
    for f in range(10):
        D = Path(f"outputs/runs/{prot}/fold_{f:02d}"); s = json.load(open(D/"subjects.json")); A = {k: set(v) for k, v in s.items()}
        assert not A["test"] & (A["val"] | A["cnn_train"] | A["head_train"]) and not A["val"] & (A["cnn_train"] | A["head_train"])
        if prot == "disjoint": assert not A["cnn_train"] & A["head_train"]
        seen += s["test"]; sizes.append((len(A["cnn_train"]), len(A["head_train"]), len(A["val"]), len(A["test"])))
        c = np.load(D/"cnn_logp.npz"); assert set(sub[c["test_idx"]]) == A["test"] and len(c["test_idx"]) == sum((sub == u).sum() for u in A["test"])
        fs = glob.glob(str(D/"*_s[0-9].npz")); assert len(fs) == heads and (D/"DONE").exists()
        for g in fs:
            t = np.load(g)["test"]; assert np.isfinite(t).all() and t.shape == (len(c["test_idx"]), 5)
    assert sorted(seen) == sorted(set(sub)); print(prot, "no leakage, every subject tested once; heads/fold", heads, "sizes(cnn,head,val,test)", sorted(set(sizes)))
rows = {r.method: r for r in pd.read_csv("results/main/pooled_metrics.csv").itertuples()}
bad = 0
def check(m, preds):
    global bad
    a = [np.mean([fn(p) for p in preds]) for fn in (lambda p: accuracy_score(y, p), lambda p: cohen_kappa_score(y, p), lambda p: f1_score(y, p, average="macro"))]
    ok = np.allclose(a, [rows[m].acc, rows[m].kappa, rows[m].mf1], atol=1e-9); bad += not ok; print(f"{m:22s} acc {a[0]:.4f} kappa {a[1]:.4f} mF1 {a[2]:.4f} match={ok}")
def gather(name):
    q = np.full(N, -1)
    for f in range(10):
        D = Path(f"outputs/runs/main/fold_{f:02d}"); c = np.load(D/"cnn_logp.npz"); q[c["test_idx"]] = (c["test"] if name == "cnn" else np.load(D/f"{name}.npz")["test"]).argmax(1)
    assert (q >= 0).all(); return q
check("cnn", [gather("cnn")])
for m in ["bilstm_feat_L3","bilstm_feat_L5","bilstm_feat_L11","bilstm_feat_L21","transformer_feat_L3","transformer_feat_L5","transformer_feat_L11","transformer_feat_L21","bilstm_soft_L11","transformer_soft_L11","random_feat_L11"]:
    check(m, [gather(f"{m}_s{s}") for s in range(3)])
# independent HMM (dense log-space reimplementation, loops written separately) and majority check on all folds
seg = np.load(P/"segment_id.npy"); lab_hmm = np.empty(N, int); maj = np.empty(N, int); cnn = gather("cnn")
for f in range(10):
    D = Path(f"outputs/runs/main/fold_{f:02d}"); c = np.load(D/"cnn_logp.npz"); tr = np.isin(sub, json.load(open(D/"subjects.json"))["all_train"])
    A = np.full((5, 5), .1); i = np.flatnonzero(tr[:-1] & tr[1:] & (seg[:-1] == seg[1:])); np.add.at(A, (y[i], y[i+1]), 1); A = np.log(A/A.sum(1, keepdims=True)); pi = np.log(np.bincount(y[tr], minlength=5)/tr.sum())
    ti = c["test_idx"]; e = c["test"] - pi
    for s in np.unique(seg[ti]):
        k = np.flatnonzero(seg[ti] == s); V = [pi + e[k[0]]]; B = []
        for t in k[1:]:
            M = V[-1][:, None] + A; B.append(M.argmax(0)); V.append(M.max(0) + e[t])
        path = [int(V[-1].argmax())]
        for b in reversed(B): path.append(int(b[path[-1]]))
        lab_hmm[ti[k]] = path[::-1]
for s in np.unique(seg):
    k = np.flatnonzero(seg == s); p = cnn[k]
    for j in range(len(k)):
        w = np.bincount(p[max(0, j-2):j+3], minlength=5); maj[k[j]] = p[j] if w[p[j]] == w.max() else w.argmax()
check("hmm", [lab_hmm]); check("majority_5", [maj])
# per-subject headline test, independent
def persub(q): return np.array([np.mean([f1_score(y[sub == u] == c, q[sub == u] == c) for c in np.unique(y[sub == u])]) for u in sorted(set(sub))])
bl = np.mean([persub(gather(f"bilstm_feat_L11_s{s}")) for s in range(3)], 0); hm = persub(lab_hmm); print("BiLSTM-HMM per-subject: mean diff %.4f better %d/78 p=%.2e" % ((bl-hm).mean(), (bl > hm).sum(), wilcoxon(bl-hm).pvalue))
t = pd.read_csv("results/main/paired_tests.csv"); r = t[(t.family == "primary") & (t.candidate == "bilstm_feat_L11") & (t.reference == "hmm")].iloc[0]; print("  reported: %.4f %d p=%.2e" % (r.subj_mf1_diff_mean, r.n_subj_better, r.wilcoxon_p))
# predicted-transition-rate bias tests (the one stratified metric previously untested)
Z = np.load("results/main/predictions.npz"); same = seg[1:] == seg[:-1]; U = sorted(set(sub)); hrs = np.array([(sub == u).sum()/120 for u in U])
rate = lambda p: np.array([((p[1:] != p[:-1]) & same & (sub[1:] == u)).sum() for u in U])/hrs
tr_ = rate(y); out = []
for m in ["cnn","majority_5","hmm","hmm_strong","random_feat_L11","bilstm_soft_L11","bilstm_feat_L11","transformer_feat_L11"]:
    v = np.mean([rate(p) for p in Z[m]], 0); out.append(dict(method=m, pred_rate=v.mean(), true_rate=tr_.mean(), bias=(v-tr_).mean(), abs_bias=np.abs(v-tr_).mean(), wilcoxon_p_vs_true=wilcoxon(v-tr_).pvalue))
pd.DataFrame(out).to_csv("results/main/transition_rate_tests.csv", index=False); print(pd.DataFrame(out).round(3).to_string())
g = pd.read_csv("results/main/training_log.csv"); h = g[g.name != "cnn"]
print("CNN min %.1f/fold, peak MiB max %.0f | heads mean %.0fs, peak MiB max %.0f | total main GPU-h %.1f" % (g[g.name=="cnn"].seconds.mean()/60, g[g.name=="cnn"].peak_mib.max(), h.seconds.mean(), h.peak_mib.max(), g.seconds.sum()/3600))
print("heads hitting 30-epoch cap:", int((h.epochs >= 30).sum()), "of", len(h), "| CNNs hitting 80 cap:", int((g[g.name=="cnn"].epochs >= 80).sum()))
print("MISMATCHES:", bad)
