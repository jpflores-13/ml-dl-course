#!/usr/bin/env python3
"""Figures and numbers for classical/05-clustering.qmd.

1. k-means by hand. Eight points, two starting centroids, two full iterations.
   Every assignment and every new centroid is computed and recorded, so the
   page can print the arithmetic rather than describe it. The eight points are
   a labeled teaching example.

2. Choosing k, on real data. The chr8 CTCF window matrix (see
   fig_classical_seqdata.py) reduced to its first 10 principal components;
   within-cluster sum of squares and mean silhouette are computed for k = 2..10.

3. Hierarchical clustering of the thirteen real ENCODE RNA-seq samples
   (classical-encode-rna-matrix.tsv.gz), average linkage on 1 - Spearman
   correlation. The merge heights are computed and the dendrogram is drawn
   from them.

4. Cluster stability. k-means is re-run on 50 bootstrap subsamples of the real
   chr8 PCA space for each k, and the mean adjusted Rand index between the
   subsample labelings and the full-data labeling is reported.

Outputs
  _generated/classical-kmeans-steps.svg
  _generated/classical-clustering-k.svg
  _generated/classical-dendrogram.svg
  _generated/classical-cluster-stability.svg
  _generated/classical-clustering-values.json

Run: python3 _scripts/fig_classical_clustering.py
"""

from __future__ import annotations

import gzip
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_classical_common import (Fig, GENERATED, color, nice_ticks,
                                 series_color, write_values)
import fig_classical_pca as pcamod
import fig_classical_seqdata as seqdata

# --------------------------------------------------------------------------
# 1. k-means by hand
# --------------------------------------------------------------------------
KM_POINTS = [("a", 1.0, 1.0), ("b", 1.5, 2.0), ("c", 3.0, 4.0), ("d", 5.0, 7.0),
             ("e", 3.5, 5.0), ("f", 4.5, 5.0), ("g", 3.5, 4.5), ("h", 1.0, 2.5)]
KM_START = [(1.0, 1.0), (5.0, 7.0)]     # the usual "pick two of the points"


def kmeans_by_hand(points, start, iters=2):
    P = np.array([[p[1], p[2]] for p in points])
    names = [p[0] for p in points]
    C = np.array(start, dtype=float)
    log = []
    for it in range(1, iters + 1):
        D = np.sqrt(((P[:, None, :] - C[None, :, :]) ** 2).sum(-1))
        a = D.argmin(axis=1)
        step = {
            "iteration": it,
            "centroids_before": [[round(float(v), 4) for v in c] for c in C],
            "distances": {names[i]: [round(float(D[i, j]), 4)
                                     for j in range(C.shape[0])]
                          for i in range(len(names))},
            "assignment": {names[i]: int(a[i]) + 1 for i in range(len(names))},
            "members": {f"cluster {j + 1}": [names[i] for i in range(len(names))
                                             if a[i] == j]
                        for j in range(C.shape[0])},
        }
        newC = np.array([P[a == j].mean(axis=0) if (a == j).any() else C[j]
                         for j in range(C.shape[0])])
        step["centroids_after"] = [[round(float(v), 4) for v in c] for c in newC]
        step["wcss"] = round(float(sum(
            ((P[a == j] - newC[j]) ** 2).sum() for j in range(C.shape[0]))), 4)
        step["moved"] = not np.allclose(newC, C)
        log.append(step)
        C = newC
    return log, P, names


# --------------------------------------------------------------------------
# 2+4. choosing k and stability, on real chr8 windows
# --------------------------------------------------------------------------
def real_k(d, n_pc=10, n_sub=2500, seed=5):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    rng = np.random.default_rng(seed)
    X = seqdata.count_kmers(d["seqs"], 6)
    X = np.log1p(X)
    X = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = (U * S)[:, :n_pc]
    sub = rng.choice(Z.shape[0], n_sub, replace=False)
    Zs = Z[sub]
    ys = d["y"][sub]

    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Zs)
        sil = float(silhouette_score(Zs, km.labels_))
        ari_truth = float(adjusted_rand_score(ys, km.labels_))
        # stability: 50 bootstrap subsamples, compare to the full labeling
        aris = []
        for b in range(50):
            idx = rng.choice(Zs.shape[0], int(0.8 * Zs.shape[0]), replace=False)
            kb = KMeans(n_clusters=k, n_init=3,
                        random_state=1000 + b).fit(Zs[idx])
            aris.append(adjusted_rand_score(km.labels_[idx], kb.labels_))
        rows.append({"k": k, "wcss": round(float(km.inertia_), 1),
                     "mean_silhouette": round(sil, 4),
                     "ari_vs_peak_label": round(ari_truth, 4),
                     "mean_bootstrap_ari": round(float(np.mean(aris)), 4),
                     "sd_bootstrap_ari": round(float(np.std(aris)), 4)})
    return rows, {"n_points": int(n_sub), "n_pcs": n_pc,
                  "pc_variance_explained": [round(float(v), 4) for v in
                                            (S ** 2 / (S ** 2).sum())[:n_pc]]}


# --------------------------------------------------------------------------
# 3. hierarchical clustering of the 13 real RNA-seq samples
# --------------------------------------------------------------------------
def rank(a):
    order = np.argsort(a)
    r = np.empty_like(order, dtype=float)
    r[order] = np.arange(len(a), dtype=float)
    return r


def hierarchical():
    genes, syms, types, counts, tpm = pcamod.build_matrix()
    keep = (tpm >= 1).all(axis=1)
    L = np.log2(tpm[keep] + 1).T                    # samples x genes
    R = np.array([rank(row) for row in L])
    C = np.corrcoef(R)                              # Spearman
    D = 1.0 - C
    labels = [f"{cl} {acc[-4:]}" for acc, cl, _, _ in pcamod.SAMPLES]

    # average linkage, written out so the merge heights are the real numbers
    clusters = {i: [i] for i in range(len(labels))}
    merges = []
    nxt = len(labels)
    active = set(clusters)
    while len(active) > 1:
        best, bi, bj = None, None, None
        for i in active:
            for j in active:
                if j <= i:
                    continue
                dij = float(np.mean([[D[a, b] for b in clusters[j]]
                                     for a in clusters[i]]))
                if best is None or dij < best:
                    best, bi, bj = dij, i, j
        merges.append({"merge": len(merges) + 1, "height": round(best, 4),
                       "left": bi, "right": bj,
                       "members": [labels[x] for x in
                                   clusters[bi] + clusters[bj]]})
        clusters[nxt] = clusters[bi] + clusters[bj]
        active.discard(bi)
        active.discard(bj)
        active.add(nxt)
        nxt += 1
    return labels, D, merges, clusters


def draw_dendrogram(labels, merges, clusters):
    n = len(labels)
    leaf_order, seen = [], set()
    # leaf order: walk the last merge recursively
    def walk(node):
        if node < n:
            leaf_order.append(node)
            return
        m = next(m for m in merges if n + merges.index(m) == node)
        walk(m["left"])
        walk(m["right"])
    # rebuild child map with explicit ids
    ids = {}
    for i, m in enumerate(merges):
        ids[n + i] = (m["left"], m["right"])

    def walk2(node):
        if node < n:
            leaf_order.append(node)
            return
        a, b = ids[node]
        walk2(a)
        walk2(b)
    walk2(n + len(merges) - 1)
    pos = {leaf: i for i, leaf in enumerate(leaf_order)}
    hmax = max(m["height"] for m in merges)

    f = Fig(700, 420, pad=(150, 56, 46, 22))
    f.xlim(0, hmax * 1.06).ylim(-0.6, n - 0.4)
    f.axes(xticks=nice_ticks(0, hmax * 1.06, 5), yticks=[],
           xlabel="merge height  (1 \u2212 Spearman correlation of log2 TPM)",
           xfmt=lambda v: f"{v:.2f}")
    xy = {}
    for i, m in enumerate(merges):
        node = n + i
        a, b = ids[node]
        ya = pos[a] if a < n else xy[a][1]
        yb = pos[b] if b < n else xy[b][1]
        xa = 0.0 if a < n else xy[a][0]
        xb = 0.0 if b < n else xy[b][0]
        h = m["height"]
        f.line(xa, ya, h, ya, width=1.4)
        f.line(xb, yb, h, yb, width=1.4)
        f.line(h, ya, h, yb, width=1.4)
        xy[node] = (h, (ya + yb) / 2)
        if h > hmax * 0.25:
            f.text(h, (ya + yb) / 2, f"{h:.3f}", dy=-5, size=10, anchor="start")
    for leaf, i in pos.items():
        f.text(f.pl - 8, f.sy(i) + 4, labels[leaf], anchor="end", size=10.5,
               px=True)
    f.save("classical-dendrogram.svg",
           f"Average-linkage dendrogram of thirteen ENCODE total RNA-seq "
           f"samples, distance 1 minus Spearman correlation of log2 TPM. "
           f"Replicates of each cell line merge first, at heights from "
           f"{min(m['height'] for m in merges):.3f}; the final merge joins "
           f"everything at {hmax:.3f}.")
    return [labels[leaf] for leaf in leaf_order]


def main():
    log, P, names = kmeans_by_hand(KM_POINTS, KM_START)
    d = seqdata.build()
    krows, kmeta = real_k(d)
    labels, D, merges, clusters = hierarchical()
    leaf_order = draw_dendrogram(labels, merges, clusters)

    best_sil = max(krows, key=lambda r: r["mean_silhouette"])
    best_stab = max(krows, key=lambda r: r["mean_bootstrap_ari"])

    write_values("classical-clustering-values.json", {
        "kmeans_teaching_points": [list(p) for p in KM_POINTS],
        "kmeans_start_centroids": [list(c) for c in KM_START],
        "kmeans_iterations": log,
        "real_chr8": kmeta,
        "choosing_k": krows,
        "best_k_by_silhouette": best_sil["k"],
        "best_k_by_bootstrap_stability": best_stab["k"],
        "silhouette_range": [min(r["mean_silhouette"] for r in krows),
                             max(r["mean_silhouette"] for r in krows)],
        "ari_vs_peak_label_at_k2": [r["ari_vs_peak_label"] for r in krows
                                    if r["k"] == 2][0],
        "dendrogram": {"samples": labels, "leaf_order": leaf_order,
                       "merges": merges,
                       "smallest_height": min(m["height"] for m in merges),
                       "largest_height": max(m["height"] for m in merges)},
    })

    # ---- figure: two iterations of k-means -------------------------------
    f = Fig(720, 360, pad=(56, 16, 46, 30))
    f.xlim(0, 13.6).ylim(0, 8)
    panel_w = 4.4
    for pi, step in enumerate(log):
        ox = pi * (panel_w + 0.5)
        C0 = np.array(step["centroids_before"])
        C1 = np.array(step["centroids_after"])
        a = [step["assignment"][nm] - 1 for nm in names]
        f.text(ox + panel_w / 2, 7.7, f"iteration {step['iteration']}", size=12)
        for i, nm in enumerate(names):
            f.point(ox + P[i, 0] * 0.62 + 0.4, P[i, 1] * 0.72 + 0.6,
                    shape="circle" if a[i] == 0 else "square",
                    fill=series_color(a[i]), r=5)
        for j in range(C0.shape[0]):
            f.point(ox + C0[j, 0] * 0.62 + 0.4, C0[j, 1] * 0.72 + 0.6,
                    shape="cross", fill=series_color(j), r=7, width=2.6)
            f.point(ox + C1[j, 0] * 0.62 + 0.4, C1[j, 1] * 0.72 + 0.6,
                    shape="diamond", fill=series_color(j), r=6,
                    stroke="currentColor", width=1.4)
        f.text(ox + panel_w / 2, 0.1, f"WCSS {step['wcss']:.2f}", size=11)
    # third panel: the final state
    ox = 2 * (panel_w + 0.5)
    last = log[-1]
    C1 = np.array(last["centroids_after"])
    a = [last["assignment"][nm] - 1 for nm in names]
    f.text(ox + panel_w / 2, 7.7, "after iteration 2", size=12)
    for i, nm in enumerate(names):
        f.point(ox + P[i, 0] * 0.62 + 0.4, P[i, 1] * 0.72 + 0.6,
                shape="circle" if a[i] == 0 else "square",
                fill=series_color(a[i]), r=5)
        f.text(ox + P[i, 0] * 0.62 + 0.4, P[i, 1] * 0.72 + 0.6, nm, dy=-9,
               size=9.5, opacity=0.8)
    for j in range(C1.shape[0]):
        f.point(ox + C1[j, 0] * 0.62 + 0.4, C1[j, 1] * 0.72 + 0.6,
                shape="diamond", fill=series_color(j), r=6,
                stroke="currentColor", width=1.4)
    f.legend([("cluster 1", series_color(0), "circle"),
              ("cluster 2", series_color(1), "square"),
              ("centroid before", "currentColor", "cross"),
              ("centroid after", "currentColor", "diamond")],
             x=f.pl + 6, y=f.pt + 14)
    f.save("classical-kmeans-steps.svg",
           f"Two iterations of k-means on eight teaching points with two "
           f"starting centroids. Points are colored and shaped by the cluster "
           f"they are assigned to, crosses mark the centroids the iteration "
           f"started from and diamonds the recomputed means. Within-cluster "
           f"sum of squares falls from {log[0]['wcss']:.2f} to "
           f"{log[1]['wcss']:.2f}.")

    # ---- figure: WCSS and silhouette against k ---------------------------
    f = Fig(680, 370, pad=(66, 70, 52, 24))
    ks = [r["k"] for r in krows]
    w = np.array([r["wcss"] for r in krows])
    s = np.array([r["mean_silhouette"] for r in krows])
    wn = (w - w.min()) / (w.max() - w.min())
    sn = (s - s.min()) / (s.max() - s.min())
    f.xlim(ks[0] - 0.4, ks[-1] + 0.4).ylim(-0.05, 1.08)
    f.axes(xticks=ks, yticks=[0, 0.5, 1.0],
           xlabel="k", ylabel="rescaled to its own range",
           yfmt=lambda v: f"{v:g}")
    f.path(list(zip(ks, wn)), stroke=series_color(0), width=2.2)
    f.path(list(zip(ks, sn)), stroke=series_color(1), width=2.2, dash="6 3")
    for k, a, b, r in zip(ks, wn, sn, krows):
        f.point(k, a, fill=series_color(0), r=4)
        f.point(k, b, shape="square", fill=series_color(1), r=4)
    f.text(ks[0], wn[0], f"WCSS {w[0]:,.0f}", dy=-9, size=10.5, anchor="start")
    f.text(ks[-1], wn[-1], f"{w[-1]:,.0f}", dy=-9, size=10.5, anchor="end")
    f.text(best_sil["k"], sn[ks.index(best_sil["k"])],
           f"best silhouette {best_sil['mean_silhouette']:.3f} at k = {best_sil['k']}",
           dy=-10, size=10.5)
    f.legend([("within-cluster sum of squares", series_color(0), "circle"),
              ("mean silhouette", series_color(1), "square")],
             x=f.pl + 14, y=f.pt + 20)
    f.save("classical-clustering-k.svg",
           f"Within-cluster sum of squares and mean silhouette for k-means on "
           f"{kmeta['n_points']:,} real chr8 windows in their first "
           f"{kmeta['n_pcs']} principal components, each rescaled to its own "
           f"range so they share an axis. WCSS falls smoothly with no elbow; "
           f"silhouette peaks at k = {best_sil['k']} with "
           f"{best_sil['mean_silhouette']:.3f}, a weak maximum.")

    # ---- figure: stability -----------------------------------------------
    f = Fig(660, 350, pad=(66, 24, 52, 24))
    ks = [r["k"] for r in krows]
    ar = [r["mean_bootstrap_ari"] for r in krows]
    sd = [r["sd_bootstrap_ari"] for r in krows]
    f.xlim(ks[0] - 0.5, ks[-1] + 0.5).ylim(0, 1.05)
    f.axes(xticks=ks, yticks=[0, 0.25, 0.5, 0.75, 1.0],
           xlabel="k", ylabel="mean adjusted Rand index over 50 subsamples",
           yfmt=lambda v: f"{v:.2f}")
    for k, a, e in zip(ks, ar, sd):
        f.line(k, max(0, a - e), k, min(1, a + e), width=1.4,
               stroke=color("ok-blue"))
        f.point(k, a, fill=color("ok-blue"), r=5)
    f.text(best_stab["k"], best_stab["mean_bootstrap_ari"],
           f"{best_stab['mean_bootstrap_ari']:.2f}", dy=-10, size=11)
    f.save("classical-cluster-stability.svg",
           f"Stability of a k-means solution on the real chr8 windows: for each "
           f"k, 50 random 80 percent subsamples are clustered again and "
           f"compared with the full solution by adjusted Rand index. Bars show "
           f"one standard deviation. Stability is highest at k = "
           f"{best_stab['k']} ({best_stab['mean_bootstrap_ari']:.2f}) and falls "
           f"as k grows.")


if __name__ == "__main__":
    main()
