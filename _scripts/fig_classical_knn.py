#!/usr/bin/env python3
"""Figures and numbers for classical/01-knn-naive-bayes.qmd.

Three computed pieces.

1. A twelve-point teaching example in two dimensions (invented, labeled as such
   in the text): every distance to the query point, sorted, so the k-nearest
   vote can be read off the page.

2. The curse of dimensionality, measured on the real chr8 CTCF feature matrix
   (fig_classical_seqdata.py). For feature subsets of growing size, the ratio
   of the farthest to the nearest neighbor distance is computed for real
   windows. No simulated points.

3. kNN on the real data: accuracy against k, and against the distance metric,
   on the held-out half of chr8. Plus multinomial naive Bayes on the same
   features, and the arithmetic showing a PWM score is a naive Bayes log-odds.

Outputs
  _generated/classical-knn-example.svg
  _generated/classical-knn-curse.svg
  _generated/classical-knn-k.svg
  _generated/classical-knn-values.json

Run: python3 _scripts/fig_classical_knn.py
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

# --------------------------------------------------------------------------
# 1. the twelve-point teaching example
#    x = DNase signal (arbitrary units), y = phastCons-like conservation
# --------------------------------------------------------------------------
POINTS = [
    ("A1", 12.0, 0.80, 1), ("A2", 10.5, 0.72, 1), ("A3", 13.5, 0.66, 1),
    ("A4", 9.0, 0.85, 1),  ("A5", 11.0, 0.58, 1), ("A6", 8.0, 0.64, 1),
    ("B1", 3.0, 0.30, 0),  ("B2", 4.5, 0.22, 0),  ("B3", 2.0, 0.44, 0),
    ("B4", 6.5, 0.38, 0),  ("B5", 5.0, 0.52, 0),  ("B6", 7.5, 0.26, 0),
]
QUERY = (7.0, 0.56)
X_SCALE = 15.0    # DNase runs 0-15, conservation runs 0-1


def euclid(p, q):
    return math.dist(p, q)


def knn_example():
    raw, scaled = [], []
    for name, x, y, lab in POINTS:
        raw.append((name, lab, euclid((x, y), QUERY)))
        scaled.append((name, lab,
                       euclid((x / X_SCALE, y), (QUERY[0] / X_SCALE, QUERY[1]))))
    raw.sort(key=lambda t: t[2])
    scaled.sort(key=lambda t: t[2])

    def vote(order, k):
        top = order[:k]
        return {"k": k, "neighbors": [t[0] for t in top],
                "votes_bound": sum(t[1] for t in top),
                "votes_unbound": k - sum(t[1] for t in top),
                "prediction": 1 if sum(t[1] for t in top) * 2 > k else 0}

    return {
        "query": list(QUERY),
        "distances_raw_units": [[n, lab, round(d, 4)] for n, lab, d in raw],
        "distances_rescaled": [[n, lab, round(d, 4)] for n, lab, d in scaled],
        "votes_raw": [vote(raw, k) for k in (1, 3, 5, 7)],
        "votes_rescaled": [vote(scaled, k) for k in (1, 3, 5, 7)],
        "note": ("the two orderings differ, which is the point: the distance "
                 "metric is the model"),
    }


# --------------------------------------------------------------------------
# 2. the curse of dimensionality, on real windows
# --------------------------------------------------------------------------
def curse(d, dims=(1, 2, 4, 8, 16, 32, 64, 136, 300, 800, 2080), n=400,
          seed=11):
    """For each feature count, the mean ratio (farthest - nearest) / nearest
    over n real query windows."""
    rng = np.random.default_rng(seed)
    X6 = np.log1p(seqdata.count_kmers(d["seqs"], 6))
    X = X6 / (X6.std(axis=0) + 1e-9)       # real 6-mer features, equal weight
    idx = rng.choice(X.shape[0], 1200, replace=False)
    qs = rng.choice(idx, n, replace=False)
    out = []
    for p in dims:
        if p > X.shape[1]:
            continue
        ratios, nears, fars = [], [], []
        for _ in range(8):                 # average over 8 random subsets
            cols = rng.choice(X.shape[1], p, replace=False)
            S = X[np.ix_(idx, cols)]
            Q = X[np.ix_(qs, cols)]
            D = np.sqrt(((Q[:, None, :] - S[None, :, :]) ** 2).sum(-1))
            D[D == 0] = np.inf
            near = D.min(axis=1)
            far = np.where(np.isinf(D), -np.inf, D).max(axis=1)
            keep = np.isfinite(near) & (near > 0)
            ratios.append(float(np.mean((far[keep] - near[keep]) / near[keep])))
            nears.append(float(near[keep].mean()))
            fars.append(float(far[keep].mean()))
        out.append({"features": int(p),
                    "mean_nearest": round(float(np.mean(nears)), 3),
                    "mean_farthest": round(float(np.mean(fars)), 3),
                    "mean_contrast_ratio": round(float(np.mean(ratios)), 3)})
    return out


# --------------------------------------------------------------------------
# 3. kNN and naive Bayes on the real data
# --------------------------------------------------------------------------
def real_knn(d):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    X = seqdata.count_kmers(d["seqs"], 4)
    y, tr = d["y"], d["is_train"]
    Xtr, Xte, ytr, yte = X[tr], X[~tr], y[tr], y[~tr]
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)

    ks = [1, 3, 5, 11, 25, 51, 101, 201, 401]
    k_curve = []
    for k in ks:
        m = KNeighborsClassifier(n_neighbors=k).fit(Ztr, ytr)
        p = m.predict_proba(Zte)[:, 1]
        k_curve.append({"k": k,
                        "auroc": round(float(roc_auc_score(yte, p)), 4),
                        "accuracy": round(float((m.predict(Zte) == yte).mean()), 4)})

    metrics = {}
    for name, kw, data in (
            ("euclidean on raw counts", {"metric": "euclidean"}, (Xtr, Xte)),
            ("euclidean on standardized counts", {"metric": "euclidean"}, (Ztr, Zte)),
            ("cosine on raw counts", {"metric": "cosine"}, (Xtr, Xte)),
            ("manhattan on standardized counts", {"metric": "manhattan"}, (Ztr, Zte))):
        a, b = data
        m = KNeighborsClassifier(n_neighbors=25, **kw).fit(a, ytr)
        p = m.predict_proba(b)[:, 1]
        metrics[name] = {"auroc": round(float(roc_auc_score(yte, p)), 3),
                         "auprc": round(float(average_precision_score(yte, p)), 3)}

    nb = MultinomialNB().fit(Xtr, ytr)
    pnb = nb.predict_proba(Xte)[:, 1]
    nb_out = {"auroc": round(float(roc_auc_score(yte, pnb)), 3),
              "auprc": round(float(average_precision_score(yte, pnb)), 3),
              "accuracy": round(float((nb.predict(Xte) == yte).mean()), 4)}
    # the ten 4-mers with the largest log-ratio between the two classes
    lr = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    order = np.argsort(-lr)[:8]
    nb_out["top_log_ratio_kmers"] = [[d["kmers"][i], round(float(lr[i]), 3)]
                                     for i in order]
    return k_curve, metrics, nb_out


# --------------------------------------------------------------------------
# a PWM score is a naive Bayes log-odds: the arithmetic, on the guide's own
# 6 bp teaching PWM (foundations/04-pwm.qmd, 8 aligned sites)
# --------------------------------------------------------------------------
SITES = ["TGACGT", "TGACGT", "TGACGA", "TGACGT",
         "TGCCGT", "AGACGT", "TGACTT", "TGACGT"]
BG = {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}


def pwm_as_naive_bayes(query="TGACGT", pseudo=0.25):
    cols = []
    for j in range(len(SITES[0])):
        counts = {b: sum(1 for s in SITES if s[j] == b) for b in "ACGT"}
        total = sum(counts.values()) + 4 * pseudo
        probs = {b: (counts[b] + pseudo) / total for b in "ACGT"}
        cols.append({"position": j + 1, "counts": counts,
                     "probs": {b: round(probs[b], 4) for b in "ACGT"},
                     "log2_odds": {b: round(math.log2(probs[b] / BG[b]), 4)
                                   for b in "ACGT"}})
    per_pos = [cols[j]["log2_odds"][query[j]] for j in range(len(query))]
    return {"aligned_sites": SITES, "pseudocount": pseudo, "columns": cols,
            "query": query,
            "per_position_log2_odds": [round(v, 4) for v in per_pos],
            "total_score_bits": round(sum(per_pos), 4),
            "equivalently": ("sum of per-position log-odds = log2 P(seq | bound) "
                             "- log2 P(seq | background) under positional "
                             "independence, which is naive Bayes")}


def main():
    ex = knn_example()
    d = seqdata.build()
    cur = curse(d)
    k_curve, metrics, nb = real_knn(d)
    pwm = pwm_as_naive_bayes()

    write_values("classical-knn-values.json", {
        "teaching_example": ex,
        "teaching_points": [list(p) for p in POINTS],
        "curse_of_dimensionality": cur,
        "curse_note": ("distances computed between real chr8 windows; only the "
                       "number of real k-mer features changes"),
        "real_data": {
            "source": "ENCODE HCT116 CTCF IDR peaks ENCFF072BUT, chr8 only",
            "windows": len(d["seqs"]), "features": int(d["X"].shape[1]),
            "train_windows": int(d["is_train"].sum()),
            "test_windows": int((~d["is_train"]).sum())},
        "knn_vs_k": k_curve,
        "knn_vs_metric": metrics,
        "naive_bayes": nb,
        "pwm_as_naive_bayes": pwm,
    })

    # ---- figure: the whole algorithm in one picture ----------------------
    f = Fig(620, 420, pad=(62, 20, 50, 20))
    f.xlim(0, 15.5).ylim(0.1, 0.95)
    f.axes(xticks=[0, 3, 6, 9, 12, 15],
           yticks=[0.2, 0.4, 0.6, 0.8],
           xlabel="DNase signal (arbitrary units)",
           ylabel="conservation", yfmt=lambda v: f"{v:.1f}")
    order = ex["distances_raw_units"]
    r3 = order[2][2]
    r7 = order[6][2]
    for r, lab in ((r3, "k = 3"), (r7, "k = 7")):
        # a circle in data space is an ellipse on screen; draw it that way
        rx = f.sx(QUERY[0] + r) - f.sx(QUERY[0])
        ry = f.sy(QUERY[1]) - f.sy(QUERY[1] + r)
        f.raw(f'<ellipse cx="{f.sx(QUERY[0]):.2f}" cy="{f.sy(QUERY[1]):.2f}" '
              f'rx="{rx:.2f}" ry="{ry:.2f}" fill="none" stroke="currentColor" '
              f'stroke-width="1.1" stroke-dasharray="4 3" opacity="0.55" />')
        f.text(QUERY[0], QUERY[1] + r, lab, dy=-5, size=10.5, opacity=0.75)
    for name, x, y, lab in POINTS:
        f.point(x, y, shape="circle" if lab else "square",
                fill=series_color(0) if lab else series_color(1), r=5)
        f.text(x, y, name, dy=-9, size=9.5, opacity=0.8)
    f.point(*QUERY, shape="cross", fill="currentColor", r=6.5, width=2.4)
    f.text(QUERY[0], QUERY[1], "query", dy=16, size=11)
    f.legend([("bound", series_color(0), "circle"),
              ("not bound", series_color(1), "square"),
              ("query region", "currentColor", "cross")],
             x=f.pl + 14, y=f.pt + 18)
    f.save("classical-knn-example.svg",
           f"Twelve labeled teaching regions in a plane of DNase signal against "
           f"conservation, with a query point at DNase {QUERY[0]:g} and "
           f"conservation {QUERY[1]:g}. Dashed rings mark the three and seven "
           f"nearest neighbors in raw units: the three nearest vote "
           f"{ex['votes_raw'][1]['votes_bound']} to "
           f"{ex['votes_raw'][1]['votes_unbound']}, the seven nearest "
           f"{ex['votes_raw'][3]['votes_bound']} to "
           f"{ex['votes_raw'][3]['votes_unbound']}.")

    # ---- figure: the curse ----------------------------------------------
    f = Fig(640, 360, pad=(64, 24, 52, 24))
    xs = [c["features"] for c in cur]
    ys = [c["mean_contrast_ratio"] for c in cur]
    f.xlim(math.log10(xs[0] if xs[0] > 0 else 1) - 0.1,
           math.log10(xs[-1]) + 0.1).ylim(0, max(ys) * 1.12)
    ticks = [1, 10, 100, 1000]
    f.axes(xticks=[math.log10(t) for t in ticks],
           yticks=nice_ticks(0, max(ys) * 1.12, 5),
           xlabel="number of real k-mer features used for the distance",
           ylabel="(farthest \u2212 nearest) / nearest",
           xfmt=lambda v: f"{10 ** v:.0f}", yfmt=lambda v: f"{v:g}")
    f.path([(math.log10(x), y) for x, y in zip(xs, ys)],
           stroke=series_color(0), width=2.2)
    for x, y in zip(xs, ys):
        f.point(math.log10(x), y, fill=series_color(0), r=4)
    f.text(math.log10(xs[-1]), ys[-1], f"{ys[-1]:.2f}", dy=-9, size=11,
           anchor="end")
    f.text(math.log10(xs[0]), ys[0], f"{ys[0]:.1f}", dy=-9, size=11,
           anchor="start")
    f.save("classical-knn-curse.svg",
           f"Contrast between the farthest and the nearest of 1,200 real chr8 "
           f"windows, as the number of k-mer features in the distance grows "
           f"from {xs[0]} to {xs[-1]}. The ratio falls from about {ys[0]:.1f} "
           f"to about {ys[-1]:.2f}: with enough features every window is "
           f"roughly the same distance from every other.")

    # ---- figure: accuracy against k --------------------------------------
    f = Fig(640, 360, pad=(66, 24, 52, 24))
    ks = [c["k"] for c in k_curve]
    au = [c["auroc"] for c in k_curve]
    f.xlim(math.log10(1) - 0.12, math.log10(max(ks)) + 0.12)
    f.ylim(min(au) * 0.97, max(au) * 1.02)
    f.axes(xticks=[math.log10(t) for t in (1, 3, 11, 51, 201, 401)],
           yticks=nice_ticks(min(au) * 0.97, max(au) * 1.02, 5),
           xlabel="k, the number of neighbors that vote",
           ylabel="held-out auROC", xfmt=lambda v: f"{10 ** v:.0f}",
           yfmt=lambda v: f"{v:.2f}")
    f.path([(math.log10(k), a) for k, a in zip(ks, au)],
           stroke=series_color(0), width=2.2)
    for k, a in zip(ks, au):
        f.point(math.log10(k), a, fill=series_color(0), r=4)
    bi = int(np.argmax(au))
    f.text(math.log10(ks[bi]), au[bi], f"k = {ks[bi]}, auROC {au[bi]:.3f}",
           dy=-10, size=11)
    f.save("classical-knn-k.svg",
           f"Held-out auROC of k-nearest neighbors on CTCF peak versus "
           f"GC-matched background windows from chr8, against k. One neighbor "
           f"gives {au[0]:.3f}; the best value here is {max(au):.3f} at "
           f"k = {ks[bi]}, after which more neighbors start to blur the "
           f"boundary.")


if __name__ == "__main__":
    main()
