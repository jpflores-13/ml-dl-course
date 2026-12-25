#!/usr/bin/env python3
"""PCA / SVD / NMF figures for classical/04-pca-svd-nmf.qmd.

The matrix is real. Thirteen ENCODE total RNA-seq gene quantification files
(GRCh38, GENCODE V29, ENCODE uniform RSEM pipeline) from five cell lines are
downloaded from encodeproject.org, joined on gene_id, and annotated with
GENCODE V29 gene symbols from UCSC. Nothing is simulated.

Outputs
  _generated/classical-encode-rna-matrix.tsv.gz   joined counts + TPM + symbols
      (cached, so the figures rebuild with no network access)
  _generated/classical-pca-scree.svg
  _generated/classical-pca-scatter.svg
  _generated/classical-pca-rawcounts.svg
  _generated/classical-nmf-parts.svg
  _generated/classical-pca-values.json            every number the page quotes

Run: python3 _scripts/fig_classical_pca.py
"""

from __future__ import annotations

import gzip
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_classical_common import (Fig, GENERATED, color, marker, nice_ticks,
                                 series_color, write_values)

# accession -> (cell line, experiment, biological replicate)
SAMPLES = [
    ("ENCFF873VWU", "GM12878", "ENCSR820PHH", 1),
    ("ENCFF345SHY", "GM12878", "ENCSR820PHH", 2),
    ("ENCFF084FUG", "GM12878", "ENCSR151NGC", 1),
    ("ENCFF928NYA", "K562", "ENCSR792OIJ", 1),
    ("ENCFF003XKT", "K562", "ENCSR792OIJ", 2),
    ("ENCFF713BHS", "K562", "ENCSR885DVH", 1),
    ("ENCFF366SYN", "K562", "ENCSR885DVH", 2),
    ("ENCFF421TJX", "K562", "ENCSR615EEK", 1),
    ("ENCFF863QWG", "HepG2", "ENCSR245ATJ", 1),
    ("ENCFF103FSL", "HepG2", "ENCSR181ZGR", 1),
    ("ENCFF692QVJ", "HepG2", "ENCSR181ZGR", 2),
    ("ENCFF435PHM", "HCT116", "ENCSR698RPL", 1),
    ("ENCFF721BRA", "MCF-7", "ENCSR355JZC", 1),
]

CELL_LINES = ["GM12878", "K562", "HepG2", "HCT116", "MCF-7"]
MATRIX = GENERATED / "classical-encode-rna-matrix.tsv.gz"
CACHE = Path(os.environ.get("CLASSICAL_CACHE", "/tmp/classical-encode-rna"))
URL = "https://www.encodeproject.org/files/{acc}/@@download/{acc}.tsv"
ATTRS_URL = ("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/"
             "wgEncodeGencodeAttrsV29.txt.gz")


# --------------------------------------------------------------------------
# the matrix
# --------------------------------------------------------------------------
def fetch(acc: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{acc}.tsv"
    if not p.exists() or p.stat().st_size == 0:
        print(f"downloading {acc}")
        urllib.request.urlretrieve(URL.format(acc=acc), p)
    return p


def gene_symbols() -> dict[str, tuple[str, str]]:
    """GENCODE V29 gene_id -> (symbol, gene_type), from the UCSC attrs table."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tsv = CACHE / "gencodeV29_attrs.tsv"
    if not tsv.exists():
        gz = CACHE / "wgEncodeGencodeAttrsV29.txt.gz"
        if not gz.exists():
            print("downloading GENCODE V29 attributes")
            urllib.request.urlretrieve(ATTRS_URL, gz)
        seen = {}
        with gzip.open(gz, "rt") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                seen[f[0]] = (f[1], f[2])
        with tsv.open("w") as out:
            for gid, (sym, typ) in sorted(seen.items()):
                out.write(f"{gid}\t{sym}\t{typ}\n")
    m = {}
    with tsv.open() as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            m[f[0]] = (f[1], f[2])
    return m


def read_one(path: Path) -> dict[str, tuple[float, float]]:
    """gene_id -> (expected_count, TPM), genes only (ENSG ids)."""
    out = {}
    with path.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        i_id = header.index("gene_id")
        i_ct = header.index("expected_count")
        i_tpm = header.index("TPM")
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if not f[i_id].startswith("ENSG"):
                continue
            out[f[i_id]] = (float(f[i_ct]), float(f[i_tpm]))
    return out


def build_matrix():
    """Returns (gene_ids, symbols, gene_types, counts [G x S], tpm [G x S])."""
    n = len(SAMPLES)
    if MATRIX.exists():
        genes, syms, types, counts, tpm = [], [], [], [], []
        with gzip.open(MATRIX, "rt") as fh:
            fh.readline()
            for line in fh:
                f = line.rstrip("\n").split("\t")
                genes.append(f[0])
                syms.append(f[1])
                types.append(f[2])
                counts.append([float(v) for v in f[3:3 + n]])
                tpm.append([float(v) for v in f[3 + n:3 + 2 * n]])
        return genes, syms, types, np.array(counts), np.array(tpm)

    tables = [read_one(fetch(acc)) for acc, *_ in SAMPLES]
    attrs = gene_symbols()
    shared = sorted(set.intersection(*(set(t) for t in tables)))
    counts = np.array([[tables[j][g][0] for j in range(n)] for g in shared])
    tpm = np.array([[tables[j][g][1] for j in range(n)] for g in shared])
    syms = [attrs.get(g, (g, "NA"))[0] for g in shared]
    types = [attrs.get(g, (g, "NA"))[1] for g in shared]
    GENERATED.mkdir(exist_ok=True)
    with gzip.open(MATRIX, "wt") as fh:
        fh.write("gene_id\tsymbol\tgene_type\t"
                 + "\t".join(f"{a}_count" for a, *_ in SAMPLES) + "\t"
                 + "\t".join(f"{a}_tpm" for a, *_ in SAMPLES) + "\n")
        for i, g in enumerate(shared):
            fh.write(f"{g}\t{syms[i]}\t{types[i]}\t"
                     + "\t".join(f"{v:.2f}" for v in counts[i]) + "\t"
                     + "\t".join(f"{v:.4f}" for v in tpm[i]) + "\n")
    print(f"wrote {MATRIX.name}")
    return shared, syms, types, counts, tpm


# --------------------------------------------------------------------------
# PCA by SVD
# --------------------------------------------------------------------------
def pca(X: np.ndarray):
    """X is samples x features. Centers columns, no scaling. Returns
    (scores, loadings, singular values, fraction of variance)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / (X.shape[0] - 1)
    return U * S, Vt, S, var / var.sum()


def nmf(V: np.ndarray, k: int, iters: int = 400, seed: int = 1):
    """Multiplicative-update NMF, Frobenius objective. V is features x samples."""
    rng = np.random.default_rng(seed)
    scale = np.sqrt(V.mean() / k)
    W = np.abs(rng.normal(scale, scale / 3, (V.shape[0], k)))
    H = np.abs(rng.normal(scale, scale / 3, (k, V.shape[1])))
    eps = 1e-10
    for _ in range(iters):
        H *= (W.T @ V) / (W.T @ W @ H + eps)
        W *= (V @ H.T) / (W @ H @ H.T + eps)
    err = np.linalg.norm(V - W @ H) / np.linalg.norm(V)
    return W, H, float(err)


def main():
    genes, syms, types, counts, tpm = build_matrix()
    labels = [cl for _, cl, _, _ in SAMPLES]
    exps = [e for _, _, e, _ in SAMPLES]
    accs = [a for a, *_ in SAMPLES]

    # Genes with TPM >= 1 in every sample: the expressed, comparable set.
    keep = (tpm >= 1).all(axis=1)
    tpm_k, counts_k = tpm[keep], counts[keep]
    kept_sym = [s for s, k in zip(syms, keep) if k]
    kept_id = [g for g, k in zip(genes, keep) if k]

    lg = np.log2(tpm_k + 1).T                      # samples x genes
    scores, loadings, sv, frac = pca(lg)

    # ---- the same PCA on untransformed counts --------------------------
    scores_raw, _, _, frac_raw = pca(counts_k.T)
    pc1_raw = scores_raw[:, 0]
    gvar = counts_k.var(axis=1, ddof=1)
    top_var = int(np.argmax(gvar))
    r_top = float(np.corrcoef(pc1_raw, counts_k[top_var])[0, 1])
    depth = counts_k.sum(axis=0)

    # ---- loadings -------------------------------------------------------
    pc1 = loadings[0]
    order = np.argsort(-np.abs(pc1))[:12]
    top_pc1 = [(kept_sym[i], kept_id[i], float(pc1[i])) for i in order]
    pc2 = loadings[1]
    order2 = np.argsort(-np.abs(pc2))[:12]
    top_pc2 = [(kept_sym[i], kept_id[i], float(pc2[i])) for i in order2]

    # ---- batch versus biology ------------------------------------------
    D = np.sqrt(((lg[:, None, :] - lg[None, :, :]) ** 2).sum(-1))
    same_exp, same_line, diff_line = [], [], []
    for i in range(len(SAMPLES)):
        for j in range(i + 1, len(SAMPLES)):
            if exps[i] == exps[j]:
                same_exp.append(D[i, j])
            elif labels[i] == labels[j]:
                same_line.append(D[i, j])
            else:
                diff_line.append(D[i, j])

    # ---- NMF on log2 TPM -------------------------------------------------
    # log2(TPM + 1) is already non-negative, and it stops the handful of very
    # abundant small RNAs from swallowing every component.
    K_NMF = 5
    W, H, nmf_err = nmf(np.log2(tpm_k + 1), k=K_NMF, iters=800, seed=3)
    Hn = H / H.sum(axis=0, keepdims=True)          # per-sample mixture weights
    # A gene is "specific" to a component when its weight there beats its
    # largest weight in any other component.
    spec_genes = []
    for c in range(K_NMF):
        spec = W[:, c] - np.delete(W, c, axis=1).max(axis=1)
        spec_genes.append([kept_sym[i] for i in np.argsort(-spec)[:8]])

    vals = {
        "n_files": len(SAMPLES),
        "cell_lines": CELL_LINES,
        "genes_in_annotation": len(genes),
        "genes_expressed_everywhere": int(keep.sum()),
        "matrix_shape": [int(keep.sum()), len(SAMPLES)],
        "variance_explained_log_tpm": [round(float(v), 4) for v in frac],
        "variance_explained_pc1_pct": round(float(frac[0]) * 100, 1),
        "variance_explained_pc2_pct": round(float(frac[1]) * 100, 1),
        "variance_explained_pc3_pct": round(float(frac[2]) * 100, 1),
        "variance_explained_pc12_pct": round(float(frac[0] + frac[1]) * 100, 1),
        "singular_values_log_tpm": [round(float(s), 2) for s in sv],
        "loading_vector_norm": round(float(np.linalg.norm(pc1)), 6),
        "largest_single_loading_abs": round(float(np.abs(pc1).max()), 5),
        "top_pc1_loadings": [[s, g, round(v, 5)] for s, g, v in top_pc1],
        "top_pc2_loadings": [[s, g, round(v, 5)] for s, g, v in top_pc2],
        "raw_counts": {
            "variance_explained": [round(float(v), 4) for v in frac_raw],
            "pc1_pct": round(float(frac_raw[0]) * 100, 1),
            "top_variance_gene": kept_sym[top_var],
            "top_variance_gene_id": kept_id[top_var],
            "top_variance_gene_share_of_total_variance_pct":
                round(float(gvar[top_var] / gvar.sum()) * 100, 1),
            "top10_variance_genes_share_pct":
                round(float(np.sort(gvar)[-10:].sum() / gvar.sum()) * 100, 1),
            "top10_variance_genes":
                [kept_sym[i] for i in np.argsort(-gvar)[:10]],
            "corr_pc1_with_top_variance_gene": round(r_top, 3),
            "corr_pc1_with_library_size": round(
                float(np.corrcoef(pc1_raw, depth)[0, 1]), 3),
        },
        "library_size_total_counts": {a: round(float(d), 1)
                                      for a, d in zip(accs, depth)},
        "distances_log_tpm": {
            "mean_same_experiment": round(float(np.mean(same_exp)), 1),
            "mean_same_cell_line_other_experiment": round(float(np.mean(same_line)), 1),
            "mean_different_cell_line": round(float(np.mean(diff_line)), 1),
            "n_pairs": [len(same_exp), len(same_line), len(diff_line)],
        },
        "nmf": {
            "k": int(H.shape[0]),
            "input": "log2(TPM + 1)",
            "relative_frobenius_error": round(nmf_err, 4),
            "weights_per_sample": {f"{a} {c}": [round(float(x), 3) for x in Hn[:, j]]
                                   for j, (a, c, _, _) in enumerate(SAMPLES)},
            "component_specific_genes": spec_genes,
            "max_weight_per_component": {
                f"component {c + 1}": [CELL_LINES[CELL_LINES.index(
                    labels[int(np.argmax(Hn[c]))])],
                    round(float(Hn[c].max()), 3)] for c in range(K_NMF)},
        },
        "samples": [{"accession": a, "cell_line": c, "experiment": e,
                     "biological_replicate": r} for a, c, e, r in SAMPLES],
    }
    write_values("classical-pca-values.json", vals)

    # ---- scree ----------------------------------------------------------
    n = len(frac)
    f = Fig(620, 330, pad=(62, 18, 48, 22))
    f.xlim(0.3, n + 0.7).ylim(0, max(frac) * 100 * 1.14)
    f.axes(xticks=list(range(1, n + 1)), yticks=nice_ticks(0, max(frac) * 100, 5),
           xlabel="principal component", ylabel="variance explained (%)",
           xfmt=lambda v: f"{v:g}")
    for i, v in enumerate(frac):
        f.rect(i + 0.72, 0, 0.56, v * 100, fill=color("ok-blue"), opacity=0.85)
    for i, v in enumerate(frac[:5]):
        f.text(i + 1, v * 100, f"{v * 100:.1f}", dy=-7, size=11)
    f.save("classical-pca-scree.svg",
           f"Scree plot of the {int(keep.sum())} gene by {len(SAMPLES)} sample "
           f"ENCODE log2 TPM matrix. PC1 takes {frac[0] * 100:.1f} percent of the "
           f"variance and PC2 {frac[1] * 100:.1f} percent; the bars fall away "
           f"steadily rather than dropping off a cliff, and the last component "
           f"is exactly zero because centering costs one degree of freedom.")

    # ---- PC1 vs PC2 -----------------------------------------------------
    f = Fig(620, 430, pad=(66, 20, 50, 20))
    x, y = scores[:, 0], scores[:, 1]
    mx = max(abs(x)) * 1.3
    my = max(abs(y)) * 1.35
    f.xlim(-mx, mx).ylim(-my, my)
    f.axes(xticks=nice_ticks(-mx, mx, 6), yticks=nice_ticks(-my, my, 6),
           xlabel=f"PC1  ({frac[0] * 100:.1f}% of variance)",
           ylabel=f"PC2  ({frac[1] * 100:.1f}%)", zero_lines=True)
    for xi, yi, lab in zip(x, y, labels):
        j = CELL_LINES.index(lab)
        f.point(xi, yi, shape=marker(j), fill=series_color(j), r=5.2)
    f.legend([(cl, series_color(j), marker(j)) for j, cl in enumerate(CELL_LINES)],
             x=f.pl + 16, y=f.pt + 18)
    f.save("classical-pca-scatter.svg",
           "First two principal components of the ENCODE log2 TPM matrix. The "
           "thirteen samples fall into five groups, one per cell line, with "
           "replicates of a line sitting together even when they come from "
           "different experiments.")

    # ---- raw counts: one gene is PC1 ------------------------------------
    f = Fig(660, 350, pad=(74, 150, 50, 24))
    g_counts = counts_k[top_var] / 1e6
    f.xlim(min(pc1_raw) * 1.1, max(pc1_raw) * 1.1)
    f.ylim(0, g_counts.max() * 1.15)
    f.axes(xticks=nice_ticks(f.x0, f.x1, 5),
           yticks=nice_ticks(0, g_counts.max() * 1.15, 5),
           xlabel="PC1 score, PCA on untransformed counts",
           ylabel=f"{kept_sym[top_var]} counts (millions)",
           xfmt=lambda v: f"{v / 1e6:.0f}M")
    for xi, yi, lab in zip(pc1_raw, g_counts, labels):
        j = CELL_LINES.index(lab)
        f.point(xi, yi, shape=marker(j), fill=series_color(j), r=5.0)
    tx = f.w - 142
    f.text(tx, f.pt + 26, f"r = {r_top:.3f}", anchor="start", size=13, px=True,
           weight="600")
    f.text(tx, f.pt + 48, f"{kept_sym[top_var]} alone holds", anchor="start",
           size=11.5, px=True)
    f.text(tx, f.pt + 64,
           f"{gvar[top_var] / gvar.sum() * 100:.1f}% of the total",
           anchor="start", size=11.5, px=True)
    f.text(tx, f.pt + 80, "variance in this matrix", anchor="start", size=11.5, px=True)
    f.save("classical-pca-rawcounts.svg",
           f"PC1 of a PCA on untransformed counts plotted against the counts of "
           f"{kept_sym[top_var]}, the single most variable gene. The thirteen "
           f"points lie almost exactly on a line, correlation {r_top:.3f}: this "
           f"component is that one gene.")

    # ---- NMF parts -------------------------------------------------------
    k = Hn.shape[0]
    f = Fig(680, 360, pad=(70, 120, 76, 22))
    f.xlim(-0.5, len(SAMPLES) - 0.5).ylim(0, 1.0)
    f.axes(xticks=[], yticks=[0, 0.25, 0.5, 0.75, 1.0],
           ylabel="share of the sample's reconstruction",
           yfmt=lambda v: f"{v:.2f}")
    for j in range(len(SAMPLES)):
        base = 0.0
        for c in range(k):
            f.rect(j - 0.36, base, 0.72, Hn[c, j], fill=series_color(c),
                   opacity=0.9)
            base += Hn[c, j]
        f.raw(f'<text x="{f.sx(j):.2f}" y="{f.sy(0) + 10:.2f}" '
              f'text-anchor="end" font-size="10.5" fill="currentColor" '
              f'transform="rotate(-40 {f.sx(j):.2f} {f.sy(0) + 10:.2f})">'
              f'{labels[j]} {accs[j][-4:]}</text>')
    f.legend([(f"component {c + 1}", series_color(c), None) for c in range(k)],
             x=f.w - 112, y=f.pt + 20)
    f.save("classical-nmf-parts.svg",
           f"Non-negative matrix factorization with {k} components on the same "
           f"TPM matrix. Each bar is one sample, split into the share each "
           f"component contributes; samples from the same cell line get the "
           f"same mixture, and no component is subtracted from another.")


if __name__ == "__main__":
    main()
