#!/usr/bin/env python3
"""Figures and numbers for classical/02-trees-forests-boosting.qmd.

Two parts.

1. The by-hand split. A ten-row teaching table (invented, labeled as such in
   the text) of candidate regions with three features. Every Gini and entropy
   number the page prints is computed from it here.

2. The real comparison. ENCODE HCT116 CTCF IDR peaks on chr8 against
   GC-matched non-peak windows (see fig_classical_seqdata.py), with counts of
   canonical k-mers as features. Logistic regression, one tree at several
   depths, a random forest and gradient boosting are fit on the chr8 training
   half and scored on the held-out half. Variable importance is computed two
   ways, then recomputed after adding genuinely correlated k-mer features.

Outputs
  _generated/classical-trees-gini.svg
  _generated/classical-trees-depth.svg
  _generated/classical-trees-importance.svg
  _generated/classical-trees-values.json

Run: python3 _scripts/fig_classical_trees.py
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_classical_common import (Fig, color, nice_ticks, series_color,
                                 write_values)
import fig_classical_seqdata as seqdata

# JASPAR MA0139.1 consensus, used only to ask whether a learned k-mer sits
# inside the known CTCF motif.
CTCF_CONSENSUS = "TGGCCACCAGGGGGCGCTA"
COMP = str.maketrans("ACGT", "TGCA")

# --------------------------------------------------------------------------
# 1. the ten-row teaching table
# --------------------------------------------------------------------------
# region, CTCF motif present, conservation (0-1), DNase signal, bound
TABLE = [
    ("R1", 1, 0.82, 14.0, 1),
    ("R2", 1, 0.61, 9.5, 1),
    ("R3", 1, 0.44, 2.1, 0),
    ("R4", 1, 0.71, 11.2, 1),
    ("R5", 0, 0.35, 8.8, 0),
    ("R6", 0, 0.78, 12.4, 1),
    ("R7", 0, 0.22, 1.4, 0),
    ("R8", 1, 0.55, 6.9, 1),
    ("R9", 0, 0.66, 3.2, 0),
    ("R10", 0, 0.18, 0.9, 0),
]
FEATURES = ["motif", "conservation", "dnase"]


def gini(labels) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    p = sum(labels) / n
    return 2 * p * (1 - p)


def entropy(labels) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    p = sum(labels) / n
    if p in (0.0, 1.0):
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def split_scores(rows, feature, threshold, measure):
    i = FEATURES.index(feature) + 1
    left = [r[-1] for r in rows if r[i] <= threshold]
    right = [r[-1] for r in rows if r[i] > threshold]
    n = len(rows)
    parent = measure([r[-1] for r in rows])
    child = (len(left) / n) * measure(left) + (len(right) / n) * measure(right)
    return {"feature": feature, "threshold": round(threshold, 4),
            "n_left": len(left), "n_right": len(right),
            "left_positive": int(sum(left)), "right_positive": int(sum(right)),
            "left": round(measure(left), 4), "right": round(measure(right), 4),
            "weighted_child": round(child, 4),
            "gain": round(parent - child, 4)}


def all_splits(rows, measure):
    out = []
    for f in FEATURES:
        i = FEATURES.index(f) + 1
        vals = sorted({r[i] for r in rows})
        cands = ([0.5] if f == "motif"
                 else [(a + b) / 2 for a, b in zip(vals, vals[1:])])
        for t in cands:
            s = split_scores(rows, f, t, measure)
            if s["n_left"] and s["n_right"]:
                out.append(s)
    return sorted(out, key=lambda s: (-s["gain"], s["feature"]))


# --------------------------------------------------------------------------
# 2. the real chr8 comparison
# --------------------------------------------------------------------------
def real_models(d):
    from sklearn.ensemble import (GradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    seqs, y, tr = d["seqs"], d["y"], d["is_train"]
    ytr, yte = y[tr], y[~tr]

    def fit_score(m, X, scale=False):
        Xtr, Xte = X[tr], X[~tr]
        if scale:
            sc = StandardScaler().fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        m.fit(Xtr, ytr)
        p, ptr = m.predict_proba(Xte)[:, 1], m.predict_proba(Xtr)[:, 1]
        return {"auroc": round(float(roc_auc_score(yte, p)), 3),
                "auprc": round(float(average_precision_score(yte, p)), 3),
                "auroc_train": round(float(roc_auc_score(ytr, ptr)), 3)}

    # how far k-mer resolution gets you
    k_sweep = {}
    for k in (4, 5, 6):
        Xk = seqdata.count_kmers(seqs, k)
        k_sweep[k] = {
            "n_features": int(Xk.shape[1]),
            "logistic regression": fit_score(
                LogisticRegression(max_iter=4000), Xk, scale=True),
            "random forest (300)": fit_score(RandomForestClassifier(
                n_estimators=300, random_state=0, n_jobs=4), Xk),
            "gradient boosting (300)": fit_score(GradientBoostingClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=3,
                random_state=0), Xk),
        }

    K = 6
    X = seqdata.count_kmers(seqs, K)
    kmers = seqdata.kmer_names(K)
    Xtr, Xte = X[tr], X[~tr]

    results = {
        "logistic regression": fit_score(
            LogisticRegression(max_iter=4000), X, scale=True),
        "one stump (depth 1)": fit_score(
            DecisionTreeClassifier(max_depth=1, random_state=0), X),
        "one tree (depth 6)": fit_score(
            DecisionTreeClassifier(max_depth=6, random_state=0), X),
        "one tree (unpruned)": fit_score(
            DecisionTreeClassifier(random_state=0), X),
        "random forest (500)": fit_score(RandomForestClassifier(
            n_estimators=500, random_state=0, n_jobs=4), X),
        "gradient boosting (500)": fit_score(GradientBoostingClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=3,
            random_state=0), X),
    }

    depths = list(range(1, 25, 2)) + [30, 40]
    sweep = []
    for dep in depths:
        m = DecisionTreeClassifier(max_depth=dep, random_state=0).fit(Xtr, ytr)
        sweep.append({
            "depth": dep,
            "train": round(float(roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])), 4),
            "test": round(float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1])), 4),
            "leaves": int(m.get_n_leaves())})

    rf = RandomForestClassifier(n_estimators=500, random_state=0,
                                n_jobs=4).fit(Xtr, ytr)
    imp = rf.feature_importances_
    order = np.argsort(-imp)[:12]
    rc = CTCF_CONSENSUS.translate(COMP)[::-1]

    def in_motif(s):
        return s in CTCF_CONSENSUS or s in rc

    impurity_top = [{"kmer": kmers[i],
                     "revcomp": kmers[i].translate(COMP)[::-1],
                     "importance": round(float(imp[i]), 5),
                     "in_ctcf_consensus": in_motif(kmers[i]) or
                     in_motif(kmers[i].translate(COMP)[::-1])}
                    for i in order]
    perm = permutation_importance(rf, Xte, yte, n_repeats=8, random_state=0,
                                  n_jobs=4, scoring="roc_auc")
    porder = np.argsort(-perm.importances_mean)[:12]
    perm_top = [{"kmer": kmers[i],
                 "importance": round(float(perm.importances_mean[i]), 5)}
                for i in porder]

    # correlated-feature dilution. The added features are real: the 7-mers
    # that extend the winning 6-mer by one base on either side.
    win_i = int(np.argmax(imp))
    best = kmers[win_i]
    X7 = seqdata.count_kmers(seqs, 7)
    k7 = seqdata.kmer_names(7)
    cols, used = [], []
    for nm in [b + best for b in "ACGT"] + [best + b for b in "ACGT"]:
        canon = min(nm, nm.translate(COMP)[::-1])
        if canon in k7 and canon not in used:
            cols.append(k7.index(canon))
            used.append(canon)
    E = X7[:, cols]
    corr = [round(float(np.corrcoef(X[:, win_i], E[:, j])[0, 1]), 3)
            for j in range(E.shape[1])]
    X2 = np.hstack([X, E])
    rf2 = RandomForestClassifier(n_estimators=500, random_state=0,
                                 n_jobs=4).fit(X2[tr], ytr)
    imp2 = rf2.feature_importances_
    dilution = {
        "winning_kmer": best,
        "importance_alone": round(float(imp[win_i]), 5),
        "importance_after_adding_correlated": round(float(imp2[win_i]), 5),
        "drop_pct": round(100 * (1 - imp2[win_i] / imp[win_i]), 1),
        "correlated_features_added": used,
        "correlation_with_winner": corr,
        "combined_importance_after": round(
            float(imp2[win_i] + imp2[X.shape[1]:].sum()), 5),
        "rank_after": int((imp2 > imp2[win_i]).sum() + 1),
        "auroc_before": round(float(roc_auc_score(
            yte, rf.predict_proba(Xte)[:, 1])), 3),
        "auroc_after": round(float(roc_auc_score(
            yte, rf2.predict_proba(X2[~tr])[:, 1])), 3),
    }
    return (results, sweep, impurity_top, perm_top, dilution, k_sweep,
            int(X.shape[1]))


def main():
    rows = TABLE
    g_parent, e_parent = gini([r[-1] for r in rows]), entropy([r[-1] for r in rows])
    g_splits = all_splits(rows, gini)
    e_splits = all_splits(rows, entropy)

    best = g_splits[0]
    i = FEATURES.index(best["feature"]) + 1
    left_rows = [r for r in rows if r[i] <= best["threshold"]]
    right_rows = [r for r in rows if r[i] > best["threshold"]]
    second = {}
    for side, side_rows in (("left", left_rows), ("right", right_rows)):
        if len({r[-1] for r in side_rows}) > 1:
            second[side] = all_splits(side_rows, gini)[0]
            second[side]["rows"] = [r[0] for r in side_rows]
        else:
            second[side] = {"pure": True, "rows": [r[0] for r in side_rows],
                            "label": side_rows[0][-1]}

    d = seqdata.build()
    (results, sweep, impurity_top, perm_top, dilution, k_sweep,
     n_feat) = real_models(d)

    vals = {
        "teaching_table": [list(r) for r in TABLE],
        "teaching_table_columns": ["region"] + FEATURES + ["bound"],
        "parent_gini": round(g_parent, 4),
        "parent_entropy": round(e_parent, 4),
        "n_candidate_splits": len(g_splits),
        "all_gini_splits": g_splits,
        "top_entropy_splits": e_splits[:5],
        "best_split": best,
        "second_level": second,
        "real_data": {
            "source": "ENCODE HCT116 CTCF IDR peaks ENCFF072BUT, chr8 only",
            "genome": "hg38 chr8 (UCSC)",
            "windows": len(d["seqs"]),
            "positives": int(d["y"].sum()),
            "train_windows": int(d["is_train"].sum()),
            "test_windows": int((~d["is_train"]).sum()),
            "features_main": n_feat,
            "k_main": 6,
            "split": "window center below chr8:90,000,000 trains",
            "median_gc_positive": round(float(np.median(d["gc"][d["y"] == 1])), 4),
            "median_gc_negative": round(float(np.median(d["gc"][d["y"] == 0])), 4),
        },
        "kmer_sweep": k_sweep,
        "model_scores": results,
        "depth_sweep": sweep,
        "impurity_importance_top": impurity_top,
        "permutation_importance_top": perm_top,
        "correlated_feature_dilution": dilution,
    }
    write_values("classical-trees-values.json", vals)

    # ---- figure: Gini of every candidate split ---------------------------
    f = Fig(700, 430, pad=(200, 24, 50, 26))
    n = len(g_splits)
    f.xlim(0, max(s["weighted_child"] for s in g_splits) * 1.2)
    f.ylim(-0.6, n - 0.4)
    f.axes(xticks=nice_ticks(0, f.x1, 5), yticks=[],
           xlabel="weighted Gini impurity of the two children",
           xfmt=lambda v: f"{v:.2f}")
    for j, s in enumerate(g_splits):
        yy = n - 1 - j
        col = color("ok-vermillion") if j == 0 else color("ok-blue")
        f.rect(0, yy - 0.3, s["weighted_child"], 0.6, fill=col, opacity=0.85)
        label = ("motif: absent | present" if s["feature"] == "motif"
                 else f"{s['feature']} \u2264 {s['threshold']:.3g}")
        f.text(f.pl - 8, f.sy(yy) + 4, label, anchor="end", size=10.5, px=True)
        f.text(s["weighted_child"], yy, f"{s['weighted_child']:.3f}", dy=4,
               size=10, anchor="start")
    f.line(g_parent, -0.6, g_parent, n - 0.4, dash="4 3", width=1.2)
    f.text(f.sx(g_parent) + 5, f.pt + 14, f"parent {g_parent:.2f}",
           anchor="start", size=11, px=True)
    f.save("classical-trees-gini.svg",
           f"Weighted Gini impurity for all {n} candidate splits of the ten-row "
           f"teaching table, best at the top. The winning split on "
           f"{best['feature']} at {best['threshold']:.3g} reaches "
           f"{best['weighted_child']:.3f}; the split on motif presence reaches "
           f"{[s['weighted_child'] for s in g_splits if s['feature'] == 'motif'][0]:.3f}, "
           f"against a parent impurity of {g_parent:.2f}.")

    # ---- figure: one tree deepens, train and test part ways --------------
    f = Fig(680, 380, pad=(64, 24, 50, 22))
    f.xlim(0, max(s["depth"] for s in sweep) + 1).ylim(0.5, 1.02)
    f.axes(xticks=[1, 10, 20, 30, 40], yticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
           xlabel="maximum depth of a single decision tree",
           ylabel="auROC", yfmt=lambda v: f"{v:.1f}")
    f.path([(s["depth"], s["train"]) for s in sweep], stroke=series_color(0),
           width=2.2)
    f.path([(s["depth"], s["test"]) for s in sweep], stroke=series_color(1),
           width=2.2, dash="6 3")
    for s in sweep:
        f.point(s["depth"], s["train"], fill=series_color(0), r=3)
        f.point(s["depth"], s["test"], shape="square", fill=series_color(1), r=3)
    rf = results["random forest (500)"]["auroc"]
    gb = results["gradient boosting (500)"]["auroc"]
    lr = results["logistic regression"]["auroc"]
    for v, nm, cn, dy in ((rf, "random forest", "ok-green", -6),
                          (gb, "gradient boosting", "ok-purple", 13),
                          (lr, "logistic regression", "ok-orange", -6)):
        f.line(0, v, f.x1, v, stroke=color(cn), width=1.5, dash="2 3")
        f.text(f.x1 - 0.6, v, f"{nm} {v:.3f}", anchor="end", dy=dy, size=11,
               fill=color(cn))
    f.legend([("chr8 training half", series_color(0), "circle"),
              ("held-out half", series_color(1), "square")],
             x=f.pl + 16, y=f.pt + 18)
    f.save("classical-trees-depth.svg",
           f"auROC of one decision tree against its maximum depth, on CTCF peak "
           f"versus GC-matched background windows from chr8 with 6-mer counts "
           f"as features. Training auROC reaches {sweep[-1]['train']:.3f} while "
           f"held-out auROC peaks near {max(s['test'] for s in sweep):.3f}; a "
           f"random forest reaches {rf:.3f}, gradient boosting {gb:.3f} and "
           f"logistic regression {lr:.3f} on the same split.")

    # ---- figure: impurity versus permutation importance ------------------
    f = Fig(700, 420, pad=(96, 24, 86, 26))
    top = impurity_top[:10]
    pm = {e["kmer"]: e["importance"] for e in perm_top}
    pm_vals = [pm.get(t["kmer"], 0.0) for t in top]
    mx = max(max(t["importance"] for t in top), max(pm_vals)) * 1.18
    f.xlim(-0.6, len(top) - 0.4).ylim(0, mx)
    f.axes(xticks=[], yticks=nice_ticks(0, mx, 5), ylabel="importance",
           yfmt=lambda v: f"{v:.3f}")
    for j, t in enumerate(top):
        f.rect(j - 0.38, 0, 0.36, t["importance"], fill=series_color(0), opacity=0.9)
        f.rect(j + 0.02, 0, 0.36, pm_vals[j], fill=series_color(1), opacity=0.9)
        f.raw(f'<text x="{f.sx(j):.2f}" y="{f.sy(0) + 13:.2f}" '
              f'text-anchor="end" font-size="10.5" fill="currentColor" '
              f'font-family="ui-monospace, monospace" '
              f'transform="rotate(-45 {f.sx(j):.2f} {f.sy(0) + 13:.2f})">'
              f'{t["kmer"]}</text>')
    f.legend([("mean decrease in impurity", series_color(0), None),
              ("permutation, held-out auROC", series_color(1), None)],
             x=f.pl + 20, y=f.pt + 18)
    f.save("classical-trees-importance.svg",
           "The ten 6-mers a random forest ranks highest by mean decrease in "
           "impurity, each paired with its permutation importance on the "
           "held-out half of chr8. The two orderings disagree, and several "
           "6-mers with high impurity importance lose almost nothing when "
           "their column is shuffled.")


if __name__ == "__main__":
    main()
