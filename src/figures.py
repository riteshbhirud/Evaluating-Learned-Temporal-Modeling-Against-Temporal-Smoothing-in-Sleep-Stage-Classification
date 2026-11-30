"""Publication figures (PDF+PNG) from results/<run>/*.csv and predictions.npz."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, str(Path(__file__).parent)); from common import *

INK, MUT, GRID = "#191919", "#666666", "#e3e3e0"
COL = {"hmm_strong": "#b04d17", "cnn": "#8a8a86", "majority_5": "#f2a600", "hmm": "#f47230", "bilstm": "#257de0", "transformer": "#00b894", "random": "#6a4ce2"}
LAB = {"cnn": "Epoch CNN", "majority_5": "Majority (5)", "hmm": "HMM", "hmm_tuned": "HMM (tuned)", "hmm_strong": "HMM (strong)", "bilstm": "BiLSTM", "transformer": "Transformer", "random": "Random Transf."}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 2, "figure.constrained_layout.use": True})
CORE = ["cnn", "hmm", "hmm_strong", "bilstm_feat_L11", "transformer_feat_L11"]
fam = lambda m: m.split("_")[0] if m.split('_')[0] in ('bilstm','transformer','random') else m
name = lambda m: LAB.get(m) or LAB[fam(m)]


def save(fig, out, n):
    fig.savefig(out / f"{n}.pdf", bbox_inches="tight"); fig.savefig(out / f"{n}.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results/main"); a = ap.parse_args()
    R = ROOT / a.res; out = R / "figures"; out.mkdir(exist_ok=True); rd = lambda n: pd.read_csv(R / n)
    pm, sg = rd("pooled_metrics.csv").set_index("method"), rd("signed_transition_profile.csv"); dd, br, tr = rd("transition_distance.csv"), rd("bout_recall.csv"), rd("transition_rates.csv").set_index("method")
    core = [m for m in CORE if m in pm.index]

    # 1 context-length curve
    Ls = [l for l in (1, 3, 5, 11, 21) if f"bilstm_feat_L{l}" in pm.index]
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for k, axx in zip(("bilstm", "transformer"), ax):
        for inp, ls, mk in (("feat", "-", "o"), ("soft", "--", "s")):
            v = [pm.loc[f"{k}_{inp}_L{l}", "mf1"] * 100 for l in Ls]; e = [pm.loc[f"{k}_{inp}_L{l}", "mf1_seed_sd"] * 100 for l in Ls]
            axx.errorbar(range(len(Ls)), v, e, color=COL[k], ls=ls, marker=mk, ms=5, label=f"{LAB[k]}, {'EEG features' if inp == 'feat' else 'CNN probabilities'}")
        if k == "transformer" and "random_feat_L1" in pm.index:
            axx.plot(range(len(Ls)), [pm.loc[f"random_feat_L{l}", "mf1"] * 100 for l in Ls], color=COL["random"], ls=":", marker="^", ms=5, label="Random Transformer (frozen)")
        for r, c in (("cnn", COL["cnn"]), ("hmm", COL["hmm"]), ("hmm_strong", COL["hmm_strong"])): axx.axhline(pm.loc[r, "mf1"] * 100, color=c, lw=1.4, label=LAB[r])
        axx.set_xticks(range(len(Ls)), Ls); axx.set_xlabel("Context length L (epochs)"); axx.set_title(LAB[k], loc="left", fontsize=9); axx.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.5, -0.75), ncol=2)
    ax[0].set_ylabel("Pooled macro-F1 (%)"); save(fig, out, "fig_context_length")

    # 2 per-class F1 for core methods (dot plot)
    fig, axx = plt.subplots(figsize=(4.6, 2.5))
    for i, m in enumerate(core):
        axx.plot(np.arange(5) + (i - 1.5) * .14, pm.loc[m, [f"f1_{s}" for s in STAGES]].astype(float) * 100, "o", ms=6, color=COL[fam(m)], label=name(m))
    axx.set_xticks(range(5), STAGES); axx.set_ylabel("F1 (%)"); axx.legend(fontsize=7, ncol=2); save(fig, out, "fig_perclass_f1")

    # 3 error by distance + signed profile
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
    bl = ["0", "1", "2-4", "5+"]
    for m in core:
        e = dd[dd.method == m].set_index("distance").error; ax[0].plot(range(4), [e[b] * 100 for b in bl], marker="o", ms=5, color=COL[fam(m)], label=name(m))
        g = sg[sg.method == m]; ax[1].plot(g.offset, g.error * 100, marker="o", ms=4, color=COL[fam(m)], label=name(m))
    ax[0].set_xticks(range(4), bl); ax[0].set_xlabel("Distance to nearest transition (epochs)"); ax[0].set_ylabel("Error rate (%)"); ax[0].legend(fontsize=7)
    ax[1].axvline(-.5, color=MUT, lw=1); ax[1].set_xlabel("Offset from transition (0 = first new-stage epoch)"); save(fig, out, "fig_transition_errors")

    # 4 short bouts + transitions per hour
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6)); bn = ["1", "2", "3", "4+"]
    for m in core:
        e = br[br.method == m].set_index("bout_len").macro_recall; ax[0].plot(range(4), [e[b] * 100 for b in bn], marker="o", ms=5, color=COL[fam(m)], label=name(m))
    ax[0].set_xticks(range(4), bn); ax[0].set_xlabel("True bout length (epochs)"); ax[0].set_ylabel("Macro recall (%)"); ax[0].legend(fontsize=7)
    for i, m in enumerate(core): ax[1].barh(i, tr.loc[m, "pred_per_hour"], height=.55, color=COL[fam(m)]); ax[1].text(tr.loc[m, "pred_per_hour"] + .15, i, f"{tr.loc[m, 'pred_per_hour']:.1f}", va="center", fontsize=7)
    ax[1].axvline(tr.true_per_hour.iloc[0], color=INK, lw=1.2, ls="--"); ax[1].text(tr.true_per_hour.iloc[0], len(core) - .4, f"true {tr.true_per_hour.iloc[0]:.1f}", fontsize=7, ha="center")
    ax[1].set_yticks(range(len(core)), [name(m) for m in core]); ax[1].set_xlabel("Predicted transitions per hour"); ax[1].grid(axis="y", visible=False); save(fig, out, "fig_bouts_transitions")

    # 5 age groups: gain over CNN
    ag = rd("age_groups.csv"); fig, axx = plt.subplots(figsize=(4.6, 2.5))
    labs = [f"{g}\n({ag[ag.age_group == g].age_min.iloc[0]}–{ag[ag.age_group == g].age_max.iloc[0]}, n={ag[ag.age_group == g].n_subjects.iloc[0]})" for g in ("younger", "middle", "older")]
    for m in core: axx.plot(range(3), [ag[(ag.age_group == g) & (ag.method == m)].subj_mf1_mean.iloc[0] * 100 for g in ("younger", "middle", "older")], marker="o", ms=6, color=COL[fam(m)], label=name(m))
    axx.set_xticks(range(3), labs); axx.set_ylabel("Subject mean macro-F1 (%)"); axx.legend(fontsize=7, ncol=2); save(fig, out, "fig_age")

    # 6 confusion matrices (row-normalised)
    cf = rd("confusions.csv"); cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#0f4a96"]); fig, ax = plt.subplots(1, len(core), figsize=(2.1 * len(core), 2.3), sharey=True)
    for axx, m in zip(ax, core):
        M = cf[cf.method == m][[f"pred_{s}" for s in STAGES]].to_numpy(); M = M / M.sum(1, keepdims=True); axx.imshow(M, cmap=cmap, vmin=0, vmax=1); axx.grid(False)
        for i in range(5):
            for j in range(5): axx.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > .55 else INK)
        axx.set_xticks(range(5), STAGES, fontsize=7); axx.set_yticks(range(5), STAGES, fontsize=7); axx.set_title(name(m), fontsize=8, loc="left")
    ax[0].set_ylabel("True stage"); save(fig, out, "fig_confusions")

    # 7 hypnograms: a recording where HMM suppresses wake bouts, chosen by rule (largest macro-F1 gap among recordings)
    z = np.load(R / "predictions.npz"); d = load_bundle(False); y, rid, oi = z["y"], d["rec_id"], d["orig_idx"]
    P = {m: z[m.replace("+", "_PLUS_")][0] for m in core}
    sc = [((P["hmm"][rid == r] != y[rid == r]).mean() - (P["cnn"][rid == r] != y[rid == r]).mean(), r) for r in range(len(d["meta"]))]
    sc.sort(); pick = {"best_for_hmm": sc[0][1], "median": sc[len(sc) // 2][1], "worst_for_hmm": sc[-1][1]}
    order = [0, 4, 1, 2, 3]; pos = {c: -i for i, c in enumerate(order)}  # W, REM, N1, N2, N3 top->bottom
    for tag, r in pick.items():
        sel = rid == r; h = (oi[sel] - oi[sel][0]) / 120; fig, ax = plt.subplots(len(core) + 1, 1, figsize=(6.8, 1.0 * (len(core) + 1)), sharex=True)
        for axx, (lab, v, c) in zip(ax, [("True", y, INK)] + [(name(m), P[m], COL[fam(m)]) for m in core]):
            pv = np.array([pos[int(i)] for i in v[sel]], float); gap = np.diff(h) > 1.5 / 120; pv2 = np.insert(pv, np.flatnonzero(gap) + 1, np.nan); h2 = np.insert(h, np.flatnonzero(gap) + 1, np.nan)
            axx.step(h2, pv2, where="post", color=c, lw=1.0)
            if lab != "True":
                bad = v[sel] != y[sel]; axx.plot(h[bad], np.full(bad.sum(), -4.6), "|", color="#ec4647", ms=4)
            axx.set_yticks([0, -1, -2, -3, -4], [STAGES[c] for c in order], fontsize=6); axx.set_ylim(-5, .6); axx.set_ylabel(lab, fontsize=7); axx.grid(axis="y", lw=.4)
        ax[-1].set_xlabel("Hours from start of retained recording (red ticks: errors)"); ax[0].set_title(f"{d['meta'][r]['key']} (age {d['meta'][r]['age']}), {tag.replace('_', ' ')}", fontsize=8, loc="left"); save(fig, out, f"fig_hypnogram_{tag}")
    print("figures ->", out)


if __name__ == "__main__":
    main()
