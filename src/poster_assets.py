"""Titled, poster-sized figures + results/README.md. Every number is read from the result CSVs."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import *
from evaluate import cm_f1
import figures as F
import matplotlib.pyplot as plt
R = ROOT / "results/main"; DJ = ROOT / "results/disjoint"; O = ROOT / "results/poster"; O.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 12})
rd = lambda n, d=R: pd.read_csv(d / n)
pm = rd("pooled_metrics.csv").set_index("method"); dm = rd("pooled_metrics.csv", DJ).set_index("method")
pt = rd("paired_tests.csv"); dpt = rd("paired_tests.csv", DJ); td = rd("transition_distance.csv"); br = rd("bout_recall.csv"); tr = rd("transition_rates.csv").set_index("method")
trt = rd("transition_rate_tests.csv").set_index("method"); ag = rd("age_groups.csv"); at = rd("age_tests.csv"); st = rd("stratified_tests.csv"); sg = rd("signed_transition_profile.csv"); gf = rd("hmm_gain_fraction.csv"); cf = rd("confusions.csv"); tl = rd("training_log.csv")
NM = {"cnn": "Epoch CNN", "majority_3": "Majority vote (3)", "majority_5": "Majority vote (5)", "majority_9": "Majority vote (9)", "hmm": "HMM (proposal)", "hmm_strong": "HMM (strong)", "random_feat_L11": "Random Transformer",
      "bilstm_soft_L11": "BiLSTM (CNN probabilities)", "transformer_soft_L11": "Transformer (CNN probabilities)", "transformer_feat_L11": "Transformer (EEG features)", "bilstm_feat_L11": "BiLSTM (EEG features)",
      "bilstm_feat_L11+hmm": "BiLSTM + HMM", "transformer_feat_L11+hmm": "Transformer + HMM", "hmm_tuned": "HMM (tuned scale)", "bilstm_feat_L1": "BiLSTM, L = 1 (no context)", "transformer_feat_L1": "Transformer, L = 1 (no context)"}
CO = {"cnn": "#8a8a86", "majority_3": "#f2a600", "majority_5": "#f2a600", "majority_9": "#f2a600", "hmm": "#f47230", "hmm_strong": "#b04d17", "random_feat_L11": "#6a4ce2", "bilstm_feat_L11": "#257de0", "transformer_feat_L11": "#00b894", "bilstm_soft_L11": "#84b9f3", "transformer_soft_L11": "#7fdcc9"}
CORE = ["cnn", "hmm", "hmm_strong", "transformer_feat_L11", "bilstm_feat_L11"]
caps = {}
def save(fig, n, cap): F.save(fig, O, n); caps[n] = cap
# subject-bootstrap CIs for pooled macro-F1
z = np.load(R / "predictions.npz"); d = load_bundle(False); y, sid, rid, seg, oi = d["labels"], d["subj_id"], d["rec_id"], d["segment_id"], d["orig_idx"]; S = 78
cm = {m: np.stack([np.bincount(sid * 25 + y * 5 + p, minlength=S * 25).reshape(S, 5, 5) for p in z[m.replace("+", "_PLUS_")]]).astype(float) for m in NM if m.replace("+", "_PLUS_") in z.files}
rng = np.random.default_rng(1); B = [rng.integers(0, S, S) for _ in range(2000)]
CI = {m: np.percentile([cm_f1(c[:, b].sum(1)).mean(-1).mean(0) for b in B], [2.5, 97.5]) for m, c in cm.items()}
for m in cm: assert abs(cm_f1(cm[m].sum(1)).mean(-1).mean(0) - pm.loc[m, "mf1"]) < 1e-9

# 1 pipeline
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 5); ax.set_title("Method: one frozen CNN, three ways to use neighboring epochs", loc="left")
def box(x, yy, w, h, t, c): ax.add_patch(plt.Rectangle((x, yy), w, h, fc="white", ec=c, lw=2.2)); ax.text(x + w / 2, yy + h / 2, t, ha="center", va="center", fontsize=11)
def arr(a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=F.MUT, lw=1.6))
box(.1, 1.95, 1.9, 1.1, "Fpz-Cz EEG\n30-s epoch\n(3,000 samples)", F.MUT); box(2.5, 1.95, 2.0, 1.1, "Epoch CNN\n(TinySleepNet\nencoder), frozen", CO["cnn"])
box(5.1, 3.8, 3.1, .95, "Majority vote (3, 5, 9)\non predicted labels", CO["majority_5"]); box(5.1, 2.0, 3.1, 1.0, "HMM decoding\non softmax / class priors", CO["hmm"]); box(5.1, .1, 3.1, 1.15, "Learned context, L = 1–21\nBiLSTM / Transformer on\nfeatures (or softmax)", CO["bilstm_feat_L11"])
box(9.0, 1.95, 1.9, 1.1, "Stage:\nW, N1, N2,\nN3, REM", F.MUT)
arr((2, 2.5), (2.5, 2.5)); [arr((4.5, 2.5), (5.1, v)) for v in (4.25, 2.5, .7)]; [arr((8.2, v), (9, 2.5)) for v in (4.25, 2.5, .7)]
save(fig, "fig1_method", "Overview. A TinySleepNet-style CNN classifies each 30-s epoch, is trained once per fold and frozen; every method starts from its outputs.")
# 2 main result
o = ["cnn", "majority_5", "hmm", "hmm_strong", "random_feat_L11", "transformer_soft_L11", "bilstm_soft_L11", "transformer_feat_L11", "bilstm_feat_L11"]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for i, m in enumerate(o):
    v = pm.loc[m, "mf1"] * 100; ax.plot([CI[m][0] * 100, CI[m][1] * 100], [i, i], color=CO[m], lw=2.5); ax.plot(v, i, "o", ms=10, color=CO[m]); ax.text(CI[m][1] * 100 + .2, i, f"{v:.1f}", va="center")
ax.set_yticks(range(len(o)), [NM[m] for m in o]); ax.set_ylim(-.6, len(o) - .4); ax.set_xlabel("Pooled macro-F1 (%), 95% subject-bootstrap interval"); ax.set_title("Learned context beats label smoothing", loc="left"); ax.grid(axis="y", visible=False)
save(fig, "fig2_main_result", "Pooled macro-F1 over all 195,469 test epochs of 78 subjects (10-fold, subject-wise). Learned models use L = 11 and average 3 seeds. Intervals describe each method alone; compare methods with the paired tests in the table, not by interval overlap. HMM (strong) was designed after seeing disjoint-run test scores.")
# 3 context length
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); Ls = [1, 3, 5, 11, 21]
for ax, k in zip(axs, ("bilstm", "transformer")):
    c = CO[f"{k}_feat_L11"]
    for inp, ls, mk, lb in (("feat", "-", "o", "EEG features"), ("soft", "--", "s", "CNN probabilities")):
        ax.errorbar(range(5), [pm.loc[f"{k}_{inp}_L{l}", "mf1"] * 100 for l in Ls], [pm.loc[f"{k}_{inp}_L{l}", "mf1_seed_sd"] * 100 for l in Ls], color=c, ls=ls, marker=mk, ms=7, label=lb)
    if k == "transformer": ax.plot(range(5), [pm.loc[f"random_feat_L{l}", "mf1"] * 100 for l in Ls], color=CO["random_feat_L11"], ls=":", marker="^", ms=7, label="Random Transformer (frozen)")
    for r in ("cnn", "hmm", "hmm_strong"): ax.axhline(pm.loc[r, "mf1"] * 100, color=CO[r], lw=1.6, label=NM[r])
    ax.set_xticks(range(5), Ls); ax.set_xlabel("Context length L (epochs)"); ax.set_title(k.replace("bilstm", "BiLSTM").replace("transformer", "Transformer"), loc="left"); ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
axs[0].set_ylabel("Pooled macro-F1 (%)"); fig.suptitle("Most of the gain comes from the first few neighboring epochs", x=.01, ha="left", fontweight="bold")
save(fig, "fig3_context_length", "Macro-F1 against context length. Bars: SD over 3 seeds. L = 1 is the no-context control. Features and CNN probabilities perform similarly here (main run); see the feature-vs-probability table for the disjoint run.")
# 4 transitions
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6)); bl = ["0", "1", "2-4", "5+"]
for m in CORE:
    e = td[td.method == m].set_index("distance").error; axs[0].plot(range(4), [e[b] * 100 for b in bl], marker="o", ms=7, color=CO[m], label=NM[m]); g = sg[sg.method == m]; axs[1].plot(g.offset, g.error * 100, marker="o", ms=5, color=CO[m])
axs[0].set_xticks(range(4), bl); axs[0].set_xlabel("Distance to nearest true transition (epochs)"); axs[0].set_ylabel("Error rate (%)"); axs[0].legend(fontsize=10); axs[0].set_title("Error by distance", loc="left")
axs[1].axvline(-.5, color=F.MUT, lw=1); axs[1].set_xlabel("Epoch offset (0 = first epoch of new stage)"); axs[1].set_ylabel("Error rate (%)"); axs[1].set_title("Error before and after a transition", loc="left")
fig.suptitle("Smoothing hurts at stage changes; learned context largely avoids it", x=.01, ha="left", fontweight="bold")
save(fig, "fig4_transitions", "Error rate near true stage transitions. Distance 0 = an epoch on either side of a transition. " + (lambda v: f"On the first epoch of a new stage (offset 0) the learned models are still slightly worse than the CNN (BiLSTM {v('bilstm_feat_L11'):.3f}, CNN {v('cnn'):.3f}).")(lambda m: sg[(sg.method == m) & (sg.offset == 0)].error.iloc[0]))
# 5 bouts and rate
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4)); bn = ["1", "2", "3", "4+"]
for m in CORE:
    e = br[br.method == m].set_index("bout_len").macro_recall; axs[0].plot(range(4), [e[b] * 100 for b in bn], marker="o", ms=7, color=CO[m], label=NM[m])
axs[0].set_xticks(range(4), bn); axs[0].set_xlabel("True bout length (epochs)"); axs[0].set_ylabel("Class-averaged recall (%)"); axs[0].legend(fontsize=10); axs[0].set_title("Recall by bout length", loc="left")
for i, m in enumerate(CORE): axs[1].barh(i, tr.loc[m, "pred_per_hour"], height=.55, color=CO[m]); axs[1].text(tr.loc[m, "pred_per_hour"] + .3, i, f"{tr.loc[m, 'pred_per_hour']:.1f}", va="center")
T = tr.true_per_hour.iloc[0]; axs[1].axvline(T, color=F.INK, ls="--", lw=1.4); axs[1].text(T + .3, 4.55, f"true {T:.2f}", ha="left"); axs[1].set_ylim(-.5, 4.9); axs[1].set_xlim(0, 27); axs[1].set_yticks(range(5), [NM[m] for m in CORE]); axs[1].set_xlabel("Predicted transitions per hour (pooled)"); axs[1].set_title("Transition rate", loc="left"); axs[1].grid(axis="y", visible=False)
fig.suptitle("HMM smoothing erases short stages and transitions", x=.01, ha="left", fontweight="bold"); save(fig, "fig5_short_stages", "Left: recall averaged over the five stages, by true bout length. Right: predicted against true transition rate.")
# 6 awakening
a, b = 608, 610; r = rid[a]; t0 = oi[rid == r][0]; h0, h1 = (oi[a] - t0) / 120, (oi[b - 1] + 1 - t0) / 120; order = [0, 4, 1, 2, 3]; pos = np.array([-order.index(c) for c in range(5)]); assert (y[a:b] == 0).all()
sel = np.flatnonzero(rid == r); t = (oi[sel] - t0) / 120; k = (t >= h0 - .2) & (t <= h1 + .2); sel, t = sel[k], t[k]; assert (np.diff(oi[sel]) == 1).all()
rows = ["true", "cnn", "hmm", "majority_5", "bilstm_feat_L11"]; fig, axs = plt.subplots(5, 1, figsize=(9, 7), sharex=True)
for ax, m in zip(axs, rows):
    v = y if m == "true" else z[m][0]; ax.axvspan(h0, h1, color="#f2a600", alpha=.3, lw=0); ax.step(t, pos[v[sel]], where="post", color=F.INK if m == "true" else CO[m], lw=2); ax.set_yticks([0, -1, -2, -3, -4], [STAGES[c] for c in order], fontsize=8); ax.set_ylim(-4.6, .6); ax.set_title("Expert labels" if m == "true" else NM[m], loc="left", fontsize=11)
axs[-1].set_xlabel("Hours from start of retained recording"); fig.suptitle("A real 1-minute awakening, erased by smoothing", x=.01, ha="left", fontweight="bold")
n_hit = {m: (z[m][0][a:b] == 0).any() for m in rows[1:]}
save(fig, "fig6_awakening_example", f"{d['meta'][r]['key']}, seed 0. Shaded: a true 2-epoch awakening. Chosen as the first match to a fixed rule (CNN and BiLSTM label wake; HMM and majority vote (5) do not), so it illustrates the failure rather than its frequency. CNN and BiLSTM each detect only the first of its two epochs. Rates are in Table 6.")
# 7 per class
fig, ax = plt.subplots(figsize=(8.6, 4.4))
for i, m in enumerate(CORE): ax.plot(np.arange(5) + (i - 2) * .14, pm.loc[m, [f"f1_{s}" for s in STAGES]].astype(float) * 100, "o", ms=9, color=CO[m], label=NM[m])
ax.set_xticks(range(5), STAGES); ax.set_xlabel("Sleep stage"); ax.set_ylabel("F1 (%)"); ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1, .5)); ax.set_title("N1 and REM benefit most from context", loc="left"); save(fig, "fig7_per_stage", "Pooled F1 per stage.")
# 8 age
fig, ax = plt.subplots(figsize=(8.6, 4.4)); G = ("younger", "middle", "older"); q = lambda g, m: ag[(ag.age_group == g) & (ag.method == m)].iloc[0]
for m in CORE: ax.plot(range(3), [q(g, m).subj_mf1_mean * 100 for g in G], marker="o", ms=9, color=CO[m], label=NM[m])
ax.set_xticks(range(3), [f"{g}\n{q(g,'cnn').age_min}–{q(g,'cnn').age_max} y, n={q(g,'cnn').n_subjects}" for g in G]); ax.set_xlabel("Age tertile"); ax.set_ylabel("Mean subject macro-F1 (%)"); ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1, .5)); ax.set_title("All methods are worse in older subjects", loc="left"); save(fig, "fig8_age", "Mean per-subject macro-F1 by age tertile (exploratory).")
# 9 confusion
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6)); cmap = F.LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#0f4a96"])
for ax, m in zip(axs, ("cnn", "hmm", "bilstm_feat_L11")):
    M = cf[cf.method == m][[f"pred_{s}" for s in STAGES]].to_numpy(); M = M / M.sum(1, keepdims=True); ax.imshow(M, cmap=cmap, vmin=0, vmax=1); ax.grid(False); ax.set_xticks(range(5), STAGES); ax.set_yticks(range(5), STAGES); ax.set_xlabel("Predicted stage"); ax.set_ylabel("True stage"); ax.set_title(NM[m], loc="left")
    for i in range(5):
        for j in range(5): ax.text(j, i, f"{M[i,j]*100:.0f}", ha="center", va="center", color="white" if M[i, j] > .55 else F.INK)
fig.suptitle("Row-normalized confusion matrices (%)", x=.01, ha="left", fontweight="bold"); save(fig, "fig9_confusion", "Percent of each true stage assigned to each predicted stage.")

# ---- guide
L = []; P = lambda *a: L.append(" ".join(a)); f3 = lambda v: f"{v:.3f}"; pf = lambda p: "<0.001" if p < .001 else f"{p:.3f}"
def tab(h, rr): P("| " + " | ".join(h) + " |"); P("|" + "---|" * len(h)); [P("| " + " | ".join(map(str, q_)) + " |") for q_ in rr]; P("")
P("# Results guide (poster and report)\n"); P("Tables and figure values are computed from the files in `results/main` and `results/disjoint` by `src/poster_assets.py`; dataset description, settings and the Liu et al. values are stated text. Figures with titles are in `results/poster` (PDF and PNG).\n")
P("## Research question\nDoes learned temporal modeling improve sleep staging beyond label-based smoothing, and how do benefits and failures differ at transitions, for N1, and across age?\n")
P("## Data and setup\n- Sleep-EDF Expanded, sleep-cassette: 153 recordings, 78 subjects (75 with two nights, 3 with one), ages 25–101; single Fpz-Cz channel, 100 Hz, 30-s epochs.\n- Preprocessing: S3+S4 merged to N3; movement/unscored epochs removed; wake trimmed to 30 min around sleep; sequences never cross removed gaps or recordings.")
bc = np.bincount(y); P("- " + f"{len(y):,} epochs: " + ", ".join(f"{s} {n:,} ({n/len(y)*100:.1f}%)" for s, n in zip(STAGES, bc)) + ". Six subjects have no N3.")
P("- 10-fold subject-wise CV (both nights together), about 63/7/8 train/validation/test subjects. Early stopping on validation macro-F1.\n- CNN: TinySleepNet-style, trained once per fold then frozen (Adam, lr 1e-4, batch 128, unweighted cross-entropy). Heads: BiLSTM and 1-layer Transformer (width 128, 4 heads), AdamW lr 3e-4, 3 seeds, L = 1, 3, 5, 11, 21.\n- HMM: Viterbi, transition matrix from training labels, emissions = softmax / class prior. It uses softmax scores over the whole night, not just labels.")
c_ = tl[tl.name == "cnn"]; hh = tl[tl.name != "cnn"]; P(f"- Compute: RTX 2080 Ti; CNN {c_.seconds.mean()/60:.1f} min per fold, heads {hh.seconds.mean():.0f} s each, {tl.seconds.sum()/3600:.0f} GPU-hours total, peak {tl.peak_mib.max()/1024:.1f} GB.\n")
P("## Table 1. Main results (pooled, 78 subjects; learned models L = 11, mean of 3 seeds)")
mth = ["cnn", "majority_3", "majority_5", "majority_9", "hmm", "hmm_strong", "random_feat_L11", "transformer_soft_L11", "bilstm_soft_L11", "transformer_feat_L11", "bilstm_feat_L11", "transformer_feat_L11+hmm", "bilstm_feat_L11+hmm"]
tab(["Method", "Acc", "Kappa", "Macro-F1", "95% CI", *[f"F1 {s}" for s in STAGES], "Mean subject macro-F1"], [[NM[m], f3(pm.loc[m, "acc"]), f3(pm.loc[m, "kappa"]), f"**{f3(pm.loc[m, 'mf1'])}**", f"{CI[m][0]:.3f}–{CI[m][1]:.3f}", *[f3(pm.loc[m, f"f1_{s}"]) for s in STAGES], f3(pm.loc[m, "subj_mf1_mean"])] for m in mth])
P("## Table 2. Context length (pooled macro-F1)"); tab(["Model", *[f"L={l}" for l in Ls]], [[n, *[f3(pm.loc[f"{k}_L{l}", "mf1"]) for l in Ls]] for n, k in (("BiLSTM, features", "bilstm_feat"), ("BiLSTM, probabilities", "bilstm_soft"), ("Transformer, features", "transformer_feat"), ("Transformer, probabilities", "transformer_soft"), ("Random Transformer", "random_feat"))])
P("## Table 3. Primary paired comparisons (Holm-corrected Wilcoxon on per-subject macro-F1; CI is a subject bootstrap of the pooled difference)"); nm = lambda m: NM.get(m, m.replace("_", " "))
tab(["Comparison", "Pooled macro-F1 diff", "95% CI", "Subjects better", "Holm p"], [[f"{nm(r.candidate)} vs {nm(r.reference)}", f"{r.pooled_mf1_diff:+.3f}", f"{r.ci_lo:+.3f} to {r.ci_hi:+.3f}", f"{r.n_subj_better}/78", pf(r.holm_p)] for r in pt[pt.family == "primary"].itertuples()])
hs = pt[(pt.family != "primary") & (pt.reference == "hmm_strong") & pt.candidate.isin(["bilstm_feat_L11", "transformer_feat_L11"])]; P("Against the strong HMM (exploratory): " + "; ".join(f"{nm(r.candidate)} {r.pooled_mf1_diff:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}, Holm p {pf(r.holm_p)})" for r in hs.itertuples()) + ".\n")
P("## Table 4. Share of the learned gain recovered by the HMM"); tab(["Learned model", "Smoother", "Fraction", "95% CI"], [[nm(r.learned), nm(r.smoother), f"{r.fraction:.2f}", f"{r.frac_lo:.2f}–{r.frac_hi:.2f}"] for r in gf[gf.learned.isin(["bilstm_feat_L11", "transformer_feat_L11"]) & gf.smoother.isin(["hmm", "hmm_strong"])].itertuples()])
P("## Table 5. Feature input minus probability input (L = 11): depends on the protocol"); tab(["Model", "Main run", "95% CI", "Disjoint-subject run (1 seed)", "95% CI"], [[k, *[x for D in (pt, dpt) for x in (lambda r: (f"{r.pooled_mf1_diff:+.3f}", f"{r.ci_lo:+.3f} to {r.ci_hi:+.3f}"))(D[(D.family == "primary") & (D.candidate == f"{m}_feat_L11") & (D.reference == f"{m}_soft_L11")].iloc[0])]] for k, m in (("BiLSTM", "bilstm"), ("Transformer", "transformer"))])
P("Disjoint run (CNN and heads trained on different subjects) macro-F1: " + ", ".join(f"{nm(m)} {f3(dm.loc[m, 'mf1'])}" for m in CORE) + ".\n")
P("## Table 6. Transitions and short bouts"); sb = br[br.bout_len == "1-3"].set_index("method")
tab(["Method", "Err d=0", "Err d=1", "Err d=2–4", "Err d=5+", "Recall bouts 1–3 (class-averaged)", "Recall bouts 1–3 (plain)", "Short wake bouts detected", "Pred. transitions/h (true %.2f pooled)" % T], [[NM[m], *[f3(td[(td.method == m) & (td.distance == b_)].error.iloc[0]) for b_ in bl], f3(sb.loc[m, "macro_recall"]), f3(sb.loc[m, "epoch_recall"]), f3(sb.loc[m, "wake_bout_detected"]), f"{tr.loc[m, 'pred_per_hour']:.1f}"] for m in mth[:11]])
P("Distance 0 = either side of a transition. Predicted-rate test against truth (exploratory, per-subject mean rate, not Holm-corrected): " + ", ".join(f"{NM[m]} p {pf(trt.loc[m,'wilcoxon_p_vs_true'])}" for m in ["cnn", "hmm", "transformer_feat_L11", "bilstm_feat_L11"]) + f". Per-subject mean true rate is {trt.true_rate.iloc[0]:.2f}/h, so do not mix it with the pooled {T:.2f}/h.\n")
P("## Table 7. Stratified per-subject tests (exploratory; Holm within metric)"); LB = {"error_dist0": "Error at transition", "short_wake_bouts_detected": "Short wake bouts detected", "recall_bout1_3": "Recall, 1–3 epoch bouts (plain)", "f1_N1": "N1 F1"}
tab(["Metric", "Comparison", "Mean diff", "95% CI", "Holm p"], [[LB[r.metric], f"{nm(r.candidate)} vs {nm(r.reference)}", f"{r.mean_diff:+.3f}", f"{r.ci_lo:+.3f} to {r.ci_hi:+.3f}", pf(r.holm_p)] for r in st[st.metric.isin(LB) & st.candidate.isin(["hmm", "bilstm_feat_L11", "transformer_feat_L11"]) & st.reference.isin(["cnn", "hmm", "bilstm_soft_L11"])].itertuples()])
P("## Table 8. Age (exploratory)"); tab(["Method", *[f"{g} ({q(g,'cnn').age_min}–{q(g,'cnn').age_max}, n={q(g,'cnn').n_subjects})" for g in G]], [[NM[m], *[f3(q(g, m).subj_mf1_mean) for g in G]] for m in CORE]); P("Spearman correlation with age: " + "; ".join(f"{r.quantity.replace('_feat_L11',' (features)')} rho={r.spearman_rho_age:+.2f}, p {pf(r.spearman_p)}" for r in at.itertuples()) + ".\n")
P("## Figures and captions"); [P(f"- **[{n}](poster/{n}.png)**: {c}") for n, c in caps.items()]; P("\nFull-size untitled figures, all-method confusion matrices and hypnograms: `results/main/figures`.\n")
P("## Wording to get right\n1. Do not say the gain is proven to come from EEG features (Table 5 differs by protocol).\n2. Do not say the HMM sees only labels; it uses softmax scores (the proposal says this and should be corrected).\n3. Learned models still lose some short awakenings relative to the CNN (Table 6, 7).\n4. The strong HMM was designed after disjoint-run test scores were seen, on the same 78 subjects (its settings were chosen on validation subjects). Tables 7–8 are exploratory.\n5. Scope: one dataset, one split, one CNN per fold; 3 seeds for heads in the main run, 1 in the disjoint run.\n6. Liu et al. (arXiv 2605.09905): the random Transformer recovers about half the trained gain with a frozen self-supervised encoder (Sleep-EDF-20: 67.96 / 72.87 / 77.29 accuracy); with a supervised encoder their frozen random Transformer (79.96) exceeds the fully supervised model (78.74, with positional encoding). Its Section 4.6 shows a qualitative transition hypnogram. The second Liu paper was not read for this guide.\n")
P("## Reused work to credit\nSleep-EDF Expanded (PhysioNet), TinySleepNet encoder design, MNE, PyTorch, scikit-learn.")
(ROOT / "results/README.md").write_text("\n".join(L) + "\n"); print("ok", len(caps), "figures; awakening detected:", n_hit)
