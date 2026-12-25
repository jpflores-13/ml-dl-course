#!/usr/bin/env python3
"""Figures and numbers for classical/06-embeddings.qmd.

Two computed pieces, and the second one is the page.

1. A geometric demonstration, labeled in the text as geometry and not as
   biological data: three isotropic clouds in 50 dimensions with *known*
   radii and *known* center-to-center distances. t-SNE and UMAP are run on
   them, and the embedded cluster radii and center distances are measured and
   compared to the true ones. This is how the page shows that neither size nor
   between-cluster distance survives.

2. Real data. The chr8 CTCF window matrix (fig_classical_seqdata.py) in its
   first 15 principal components. PCA, t-SNE at three perplexities and UMAP at
   three n_neighbors values are computed on exactly the same input, and each
   embedding is scored for how much of the local neighborhood it keeps
   (k-nearest-neighbor label agreement) against how separated the two classes
   look. The contrast with the held-out auROC a classifier gets on the same
   features is the point.

Outputs
  _generated/classical-embed-geometry.svg
  _generated/classical-embed-real.svg
  _generated/classical-embed-dials.svg
  _generated/classical-embeddings-values.json

Run: python3 _scripts/fig_classical_embeddings.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_classical_common import (Fig, color, marker, nice_ticks,
                                 series_color, write_values)
import fig_classical_seqdata as seqdata

SEED = 3


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def cluster_geometry(Z, labels):
    """Radius (mean distance to own center) and center-to-center distances."""
    ks = sorted(set(labels))
    cent = {k: Z[labels == k].mean(axis=0) for k in ks}
    rad = {int(k): float(np.mean(np.linalg.norm(Z[labels == k] - cent[k], axis=1)))
           for k in ks}
    dist = {}
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            dist[f"{a}-{b}"] = float(np.linalg.norm(cent[a] - cent[b]))
    return rad, dist


def neighborhood_agreement(Z, labels, k=30):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    _, idx = nn.kneighbors(Z)
    same = (labels[idx[:, 1:]] == labels[:, None]).mean()
    return float(same)


def neighbor_overlap(Zhigh, Zlow, k=30):
    """Fraction of each point's k nearest neighbors in the input space that
    are still among its k nearest in the embedding."""
    from sklearn.neighbors import NearestNeighbors
    a = NearestNeighbors(n_neighbors=k + 1).fit(Zhigh).kneighbors(Zhigh)[1][:, 1:]
    b = NearestNeighbors(n_neighbors=k + 1).fit(Zlow).kneighbors(Zlow)[1][:, 1:]
    keep = [len(set(a[i]) & set(b[i])) / k for i in range(len(a))]
    return float(np.mean(keep))


# --------------------------------------------------------------------------
# 1. the geometric demonstration
# --------------------------------------------------------------------------
def geometry_demo(n_per=350, dim=50):
    from sklearn.manifold import TSNE
    import umap

    rng = np.random.default_rng(SEED)
    radii = [1.0, 3.0, 1.0]
    centers = np.zeros((3, dim))
    centers[1, 0] = 10.0       # cluster 2 is 10 units from cluster 1
    centers[2, 0] = 60.0       # cluster 3 is 60 units from cluster 1
    X, y = [], []
    for c in range(3):
        v = rng.normal(size=(n_per, dim))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        r = radii[c] * rng.random(n_per) ** (1 / dim)
        X.append(centers[c] + v * r[:, None] * np.sqrt(dim))
        y += [c] * n_per
    X = np.vstack(X)
    y = np.array(y)

    true_rad, true_dist = cluster_geometry(X, y)
    out = {"true_radii": {k: round(v, 3) for k, v in true_rad.items()},
           "true_center_distances": {k: round(v, 3) for k, v in true_dist.items()},
           "dimensions": dim, "points_per_cluster": n_per,
           "designed_radii": radii,
           "designed_center_offsets": [0.0, 10.0, 60.0]}

    embeds = {}
    ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(X)
    um = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(X)
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    pc = (U * S)[:, :2]
    for name, Z in (("PCA", pc), ("t-SNE", ts), ("UMAP", um)):
        r, dd = cluster_geometry(Z, y)
        embeds[name] = {
            "radii": {k: round(v, 3) for k, v in r.items()},
            "center_distances": {k: round(v, 3) for k, v in dd.items()},
            "radius_ratio_1_to_2": round(r[1] / r[0], 3),
            "true_radius_ratio_1_to_2": round(true_rad[1] / true_rad[0], 3),
            "distance_ratio_far_to_near": round(dd["0-2"] / dd["0-1"], 3),
            "true_distance_ratio_far_to_near": round(
                true_dist["0-2"] / true_dist["0-1"], 3),
            "neighbor_overlap_k30": round(neighbor_overlap(X, Z, 30), 3),
        }
    out["embeddings"] = embeds
    return out, X, y, {"PCA": pc, "t-SNE": ts, "UMAP": um}


# --------------------------------------------------------------------------
# 2. real chr8 windows
# --------------------------------------------------------------------------
def real_embeddings(d, n_sub=2000, n_pc=15):
    from sklearn.linear_model import LogisticRegression
    from sklearn.manifold import TSNE
    from sklearn.metrics import roc_auc_score
    import umap

    rng = np.random.default_rng(SEED)
    X6 = np.log1p(seqdata.count_kmers(d["seqs"], 6))
    Xc = X6 - X6.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = (U * S)[:, :n_pc]
    sub = rng.choice(Z.shape[0], n_sub, replace=False)
    Zs, ys = Z[sub], d["y"][sub]

    tr = d["is_train"]
    lr = LogisticRegression(max_iter=4000).fit(X6[tr], d["y"][tr])
    auroc = float(roc_auc_score(d["y"][~tr], lr.predict_proba(X6[~tr])[:, 1]))

    results, coords = {}, {}
    coords["PCA"] = Zs[:, :2]
    for p in (5, 30, 100):
        coords[f"t-SNE perplexity {p}"] = TSNE(
            n_components=2, perplexity=p, init="pca",
            random_state=SEED).fit_transform(Zs)
    for nn in (5, 15, 60):
        coords[f"UMAP n_neighbors {nn}"] = umap.UMAP(
            n_neighbors=nn, min_dist=0.1, random_state=SEED).fit_transform(Zs)
    for name, C in coords.items():
        results[name] = {
            "label_agreement_k30": round(neighborhood_agreement(C, ys, 30), 4),
            "neighbor_overlap_with_pc_space_k30": round(
                neighbor_overlap(Zs, C, 30), 3),
        }
    results["input space (15 PCs)"] = {
        "label_agreement_k30": round(neighborhood_agreement(Zs, ys, 30), 4),
        "neighbor_overlap_with_pc_space_k30": 1.0}
    return {
        "n_points_embedded": n_sub, "n_pcs": n_pc,
        "pc_variance_explained_first5": [round(float(v), 4) for v in
                                         (S ** 2 / (S ** 2).sum())[:5]],
        "held_out_auroc_logistic_on_same_features": round(auroc, 3),
        "embeddings": results,
    }, coords, ys


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def scatter_panels(name, panels, labels, label_names, alt, width=700,
                   height=260, cols=3, captions=None):
    rows = (len(panels) + cols - 1) // cols
    f = Fig(width, height, pad=(10, 10, 10, 26))
    pw = width / cols
    ph = (height - 30) / rows - 12
    f.xlim(0, width).ylim(0, height)
    for i, (title, Z) in enumerate(panels):
        cx = (i % cols) * pw
        cy = 22 + (i // cols) * ((height - 30) / rows)
        zx = Z[:, 0]
        zy = Z[:, 1]
        sx = (pw - 26) / max(np.ptp(zx), 1e-9)
        sy = (ph - 26) / max(np.ptp(zy), 1e-9)
        s = min(sx, sy)
        ox = cx + 13 + (pw - 26 - np.ptp(zx) * s) / 2
        oy = cy + 13 + (ph - 26 - np.ptp(zy) * s) / 2
        for j in range(len(Z)):
            px = ox + (zx[j] - zx.min()) * s
            py = height - (oy + (zy[j] - zy.min()) * s)
            f.point(px, py, shape=marker(int(labels[j])),
                    fill=series_color(int(labels[j])), r=1.9, opacity=0.75,
                    px_coords=True)
        f.text(cx + pw / 2, cy - 6, title, size=11.5, px=True)
        if captions:
            f.text(cx + pw / 2, cy + ph + 24, captions[i], size=10, px=True,
                   opacity=0.85)
    for i, nm in enumerate(label_names):
        f.point(16 + i * 150, height - 12, shape=marker(i), fill=series_color(i),
                r=4.2, px_coords=True)
        f.text(26 + i * 150, height - 8, nm, anchor="start", size=10.5, px=True)
    f.save(name, alt)


def main():
    geo, Xg, yg, Zg = geometry_demo()
    real, coords, ys = real_embeddings(seqdata.build())

    write_values("classical-embeddings-values.json", {
        "geometric_demonstration": geo,
        "geometric_demonstration_note": (
            "three isotropic clouds in 50 dimensions with radii and separations "
            "chosen by hand; this is geometry, not a biological dataset"),
        "real_data": {
            "source": "ENCODE HCT116 CTCF IDR peaks ENCFF072BUT, chr8 only",
            "features": "log1p counts of 2080 canonical 6-mers",
            **real},
    })

    caps = []
    for nm in ("PCA", "t-SNE", "UMAP"):
        e = geo["embeddings"][nm]
        caps.append(f"radius ratio {e['radius_ratio_1_to_2']:.2f}"
                    f" (true {e['true_radius_ratio_1_to_2']:.2f}),"
                    f" distance ratio {e['distance_ratio_far_to_near']:.2f}"
                    f" (true {e['true_distance_ratio_far_to_near']:.2f})")
    scatter_panels(
        "classical-embed-geometry.svg",
        [(nm, Zg[nm]) for nm in ("PCA", "t-SNE", "UMAP")],
        yg, ["cluster 1 (small)", "cluster 2 (wide)", "cluster 3 (far)"],
        (f"The same three clouds of points, built in 50 dimensions with cluster "
         f"2 three times as wide as cluster 1 and cluster 3 six times farther "
         f"away than cluster 2, shown under PCA, t-SNE and UMAP. PCA keeps both "
         f"ratios; t-SNE and UMAP flatten the width difference to "
         f"{geo['embeddings']['t-SNE']['radius_ratio_1_to_2']:.2f} and "
         f"{geo['embeddings']['UMAP']['radius_ratio_1_to_2']:.2f} and the "
         f"distance ratio to "
         f"{geo['embeddings']['t-SNE']['distance_ratio_far_to_near']:.2f} and "
         f"{geo['embeddings']['UMAP']['distance_ratio_far_to_near']:.2f}."),
        captions=caps, height=280)

    names = ["PCA", "t-SNE perplexity 30", "UMAP n_neighbors 15"]
    caps = [f"local label agreement "
            f"{real['embeddings'][n]['label_agreement_k30']:.3f}" for n in names]
    scatter_panels(
        "classical-embed-real.svg",
        [(n, coords[n]) for n in names], ys,
        ["background window", "CTCF peak window"],
        (f"{real['n_points_embedded']:,} real chr8 windows, half CTCF peaks and "
         f"half GC-matched background, in the same {real['n_pcs']} principal "
         f"components, shown under PCA, t-SNE and UMAP. The UMAP panel splits "
         f"into separate islands, yet a logistic regression on the same "
         f"features reaches only "
         f"{real['held_out_auroc_logistic_on_same_features']:.3f} auROC on "
         f"held-out chr8: the islands are not the two classes."),
        captions=caps, height=280)

    names = ["t-SNE perplexity 5", "t-SNE perplexity 30", "t-SNE perplexity 100",
             "UMAP n_neighbors 5", "UMAP n_neighbors 15", "UMAP n_neighbors 60"]
    caps = [f"{real['embeddings'][n]['neighbor_overlap_with_pc_space_k30']:.2f} "
            f"neighbor overlap" for n in names]
    scatter_panels(
        "classical-embed-dials.svg",
        [(n, coords[n]) for n in names], ys,
        ["background window", "CTCF peak window"],
        ("The same real windows at three perplexities and three n_neighbors "
         "values. Turning the dial changes how many islands appear and how far "
         "apart they sit, without changing the data at all; the number under "
         "each panel is the fraction of each point's 30 nearest neighbors in "
         "the principal-component space that are still among its 30 nearest in "
         "the picture."),
        captions=caps, width=760, height=520, cols=3)


if __name__ == "__main__":
    main()
