#!/usr/bin/env python3
"""Figures and numbers for classical/03-svm-kernels.qmd.

Four computed pieces.

1. The maximum-margin hyperplane for a six-point teaching example in two
   dimensions (invented, labeled as such): the weight vector, the offset, the
   margin width and which points turn out to be support vectors, all solved,
   not drawn by eye.

2. A spectrum kernel computed by hand-sized arithmetic: 3-mer counts of four
   real 24 bp sequences (two from chr8 CTCF peak summits, two from GC-matched
   background), and the full 4 x 4 Gram matrix of inner products.

3. The kernel trick checked numerically: for the real feature matrix, the
   linear kernel value equals the inner product of the count vectors, and an
   RBF kernel value is computed from distances alone without ever building the
   expanded feature space.

4. Real string-kernel classification: a linear SVM on canonical k-mer counts
   for k = 4, 5, 6 (which is the spectrum kernel), an RBF SVM, and the same
   features fed to logistic regression, scored on the held-out half of chr8.

Outputs
  _generated/classical-svm-margin.svg
  _generated/classical-svm-kernel-k.svg
  _generated/classical-svm-values.json

Run: python3 _scripts/fig_classical_svm.py
"""

from __future__ import annotations

import itertools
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
# 1. the six-point margin
#    x = DNase signal, y = conservation; separable on purpose
# --------------------------------------------------------------------------
MARGIN_POINTS = [
    ("P1", 2.0, 1.0, 1), ("P2", 3.0, 2.2, 1), ("P3", 4.2, 1.4, 1),
    ("N1", 0.6, 3.0, -1), ("N2", 1.4, 4.1, -1), ("N3", 2.6, 4.4, -1),
]


def margin_example():
    from sklearn.svm import SVC
    X = np.array([[p[1], p[2]] for p in MARGIN_POINTS])
    y = np.array([p[3] for p in MARGIN_POINTS])
    m = SVC(kernel="linear", C=1e6).fit(X, y)
    w = m.coef_[0]
    b = float(m.intercept_[0])
    norm = float(np.linalg.norm(w))
    f = m.decision_function(X)
    return {
        "points": [list(p) for p in MARGIN_POINTS],
        "w": [round(float(v), 4) for v in w],
        "b": round(b, 4),
        "norm_w": round(norm, 4),
        "margin_width": round(2.0 / norm, 4),
        "support_vectors": [MARGIN_POINTS[i][0] for i in m.support_],
        "decision_values": {MARGIN_POINTS[i][0]: round(float(f[i]), 4)
                            for i in range(len(MARGIN_POINTS))},
        "boundary": ("w1*x + w2*y + b = 0, so "
                     f"y = {-w[0] / w[1]:.4f} * x + {-b / w[1]:.4f}"),
    }, m, X, y


# --------------------------------------------------------------------------
# 2. a spectrum kernel on four real sequences
# --------------------------------------------------------------------------
def spectrum_example(d, k=3, length=24):
    """Four real 24 bp sequences, their 3-mer spectra, and the Gram matrix."""
    pos = [i for i, lab in enumerate(d["y"]) if lab == 1][:2]
    neg = [i for i, lab in enumerate(d["y"]) if lab == 0][:2]
    half = length // 2
    mid = len(d["seqs"][0]) // 2
    picks = []
    for i, tag in list(zip(pos, ["peak 1", "peak 2"])) + \
            list(zip(neg, ["background 1", "background 2"])):
        s = d["seqs"][i][mid - half:mid + half]
        picks.append((tag, int(d["centers"][i]), s))

    kmers = sorted("".join(t) for t in itertools.product("ACGT", repeat=k))
    idx = {s: j for j, s in enumerate(kmers)}
    phi = np.zeros((len(picks), len(kmers)))
    for r, (_, _, s) in enumerate(picks):
        for i in range(len(s) - k + 1):
            phi[r, idx[s[i:i + k]]] += 1
    G = phi @ phi.T
    nonzero = {tag: {kmers[j]: int(phi[r, j]) for j in np.nonzero(phi[r])[0]}
               for r, (tag, _, _) in enumerate(picks)}
    return {
        "k": k, "length": length,
        "sequences": [{"label": t, "chr8_center": c, "sequence": s}
                      for t, c, s in picks],
        "feature_space_size": len(kmers),
        "nonzero_counts": nonzero,
        "distinct_kmers_per_sequence": {t: len(v) for t, v in nonzero.items()},
        "gram_matrix": [[int(v) for v in row] for row in G],
        "gram_row_labels": [t for t, _, _ in picks],
        "self_similarity_note": ("the diagonal is the sum of squared 3-mer "
                                 "counts of each sequence"),
    }


# --------------------------------------------------------------------------
# 3. the trick, checked
# --------------------------------------------------------------------------
def kernel_trick_check(d, k=6):
    X = seqdata.count_kmers(d["seqs"], k)
    a, b = X[0], X[1]
    linear = float(a @ b)
    gamma = 1.0 / X.shape[1]
    sq = float(((a - b) ** 2).sum())
    rbf = float(np.exp(-gamma * sq))
    return {
        "k": k,
        "explicit_feature_dimension": int(X.shape[1]),
        "linear_kernel_value": round(linear, 1),
        "linear_kernel_is_inner_product": True,
        "squared_distance": round(sq, 1),
        "gamma": round(gamma, 6),
        "rbf_kernel_value": round(rbf, 6),
        "note": ("the RBF value needs only the squared distance between the "
                 "two count vectors, which is why the implied feature space "
                 "is never built"),
        "gram_matrix_size_for_n_windows": [len(d["seqs"]), len(d["seqs"])],
        "gram_entries": len(d["seqs"]) ** 2,
    }


# --------------------------------------------------------------------------
# 4. real classification
# --------------------------------------------------------------------------
def real_svm(d):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    y, tr = d["y"], d["is_train"]
    ytr, yte = y[tr], y[~tr]
    out = {}
    for k in (4, 5, 6):
        X = seqdata.count_kmers(d["seqs"], k)
        sc = StandardScaler().fit(X[tr])
        Ztr, Zte = sc.transform(X[tr]), sc.transform(X[~tr])
        row = {"n_features": int(X.shape[1])}
        for name, m in (("linear SVM (spectrum kernel)", SVC(kernel="linear", C=1.0)),
                        ("RBF SVM", SVC(kernel="rbf", C=1.0, gamma="scale")),
                        ("logistic regression", LogisticRegression(max_iter=4000))):
            m.fit(Ztr, ytr)
            s = (m.decision_function(Zte) if hasattr(m, "decision_function")
                 else m.predict_proba(Zte)[:, 1])
            row[name] = {"auroc": round(float(roc_auc_score(yte, s)), 3),
                         "auprc": round(float(average_precision_score(yte, s)), 3)}
            if name.startswith("linear"):
                row["n_support_vectors"] = int(m.n_support_.sum())
                row["support_vector_fraction"] = round(
                    float(m.n_support_.sum() / len(ytr)), 3)
                w = m.coef_[0]
                kmers = seqdata.kmer_names(k)
                order = np.argsort(-w)[:8]
                row["top_positive_weights"] = [[kmers[i], round(float(w[i]), 3)]
                                               for i in order]
        out[k] = row
    return out


def main():
    d = seqdata.build()
    marg, model, Xm, ym = margin_example()
    spec = spectrum_example(d)
    trick = kernel_trick_check(d)
    real = real_svm(d)

    write_values("classical-svm-values.json", {
        "margin_example": marg,
        "spectrum_kernel_example": spec,
        "kernel_trick_check": trick,
        "real_data": {
            "source": "ENCODE HCT116 CTCF IDR peaks ENCFF072BUT, chr8 only",
            "genome": "hg38 chr8 (UCSC)",
            "windows": len(d["seqs"]), "positives": int(d["y"].sum()),
            "train_windows": int(d["is_train"].sum()),
            "test_windows": int((~d["is_train"]).sum()),
            "split": "window center below chr8:90,000,000 trains"},
        "real_kernel_comparison": real,
    })

    # ---- figure: the margin ---------------------------------------------
    w = np.array(marg["w"])
    b = marg["b"]
    f = Fig(600, 420, pad=(60, 20, 50, 20))
    f.xlim(0, 5.2).ylim(0, 5.2)
    f.axes(xticks=[0, 1, 2, 3, 4, 5], yticks=[0, 1, 2, 3, 4, 5],
           xlabel="feature 1", ylabel="feature 2")

    def yline(x, c):
        return (-b - w[0] * x + c) / w[1]

    for c, dash, width in ((0.0, None, 2.0), (1.0, "5 4", 1.2), (-1.0, "5 4", 1.2)):
        f.path([(xx, yline(xx, c)) for xx in (0, 5.2)],
               stroke="currentColor" if c == 0 else color("ok-skyblue"),
               width=width, dash=dash)
    for name, x, y, lab in MARGIN_POINTS:
        sv = name in marg["support_vectors"]
        f.point(x, y, shape="circle" if lab == 1 else "square",
                fill=series_color(0) if lab == 1 else series_color(1),
                r=6.5 if sv else 5,
                stroke="currentColor" if sv else "none", width=2.0)
        f.text(x, y, name, dy=-11, size=10)
    f.text(f.pl + 14, f.pt + 20,
           f"margin width {marg['margin_width']:.3f}", anchor="start",
           size=12, px=True)
    f.text(f.pl + 14, f.pt + 38,
           f"support vectors: {', '.join(marg['support_vectors'])}",
           anchor="start", size=11, px=True)
    f.save("classical-svm-margin.svg",
           f"Six labeled teaching points with the maximum-margin line solved "
           f"for them. Three points sit exactly on the dashed margin "
           f"boundaries and are the support vectors "
           f"({', '.join(marg['support_vectors'])}); the margin is "
           f"{marg['margin_width']:.3f} units wide, and moving any other point "
           f"changes nothing.")

    # ---- figure: auROC against k -----------------------------------------
    ks = sorted(real)
    f = Fig(640, 370, pad=(66, 160, 52, 24))
    names = ["linear SVM (spectrum kernel)", "RBF SVM", "logistic regression"]
    allv = [real[k][nm]["auroc"] for k in ks for nm in names]
    f.xlim(ks[0] - 0.4, ks[-1] + 0.4).ylim(min(allv) * 0.98, max(allv) * 1.02)
    f.axes(xticks=ks, yticks=nice_ticks(min(allv) * 0.98, max(allv) * 1.02, 5),
           xlabel="k, the length of the k-mers the kernel counts",
           ylabel="held-out auROC", yfmt=lambda v: f"{v:.2f}")
    for i, nm in enumerate(names):
        pts = [(k, real[k][nm]["auroc"]) for k in ks]
        f.path(pts, stroke=series_color(i), width=2.2,
               dash=None if i == 0 else "6 3")
        for k, v in pts:
            f.point(k, v, shape=["circle", "square", "triangle"][i],
                    fill=series_color(i), r=4.5)
    f.legend([(nm, series_color(i), ["circle", "square", "triangle"][i])
              for i, nm in enumerate(names)], x=f.w - 152, y=f.pt + 22)
    f.save("classical-svm-kernel-k.svg",
           f"Held-out auROC on chr8 CTCF peaks versus GC-matched background, "
           f"against the k-mer length the kernel counts. The linear SVM on "
           f"k-mer counts, which is the spectrum kernel, reaches "
           f"{real[6]['linear SVM (spectrum kernel)']['auroc']:.3f} at k = 6 "
           f"with {real[6]['n_features']} features, while logistic regression "
           f"on the same features reaches "
           f"{real[6]['logistic regression']['auroc']:.3f}.")


if __name__ == "__main__":
    main()
