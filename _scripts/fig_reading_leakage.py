#!/usr/bin/env python3
"""Measure how much a sequence classifier gains from a leaky split.

Real data only. Positives are 200 bp windows on ENCODE HCT116 CTCF IDR peak
summits (ENCFF072BUT); negatives are windows 10 kb away from the same summit
that do not overlap any peak in the file. Features are reverse-complement
collapsed 6-mer frequencies; the model is L2 logistic regression. The same
windows and the same model are scored under four splits:

  tiled_random   overlapping tiles of a peak split at random across train/test
  peak_grouped   all tiles of a peak kept on one side; chromosomes mixed
  chrom_holdout  train on chr1, chr2, chr19, chr21, chr22; test on chr8
  chrom_holdout_pooled_fs
                 chromosome holdout, but the 300 features are chosen using
                 train and test together, the way a pipeline leaks when
                 selection happens before the split

Writes _generated/reading_leakage.json and _generated/reading_leakage.svg.

Inputs are downloaded once into --cache (default: $TMPDIR/ml-dl-course-cache):
  https://www.encodeproject.org/files/ENCFF072BUT/@@download/ENCFF072BUT.bed.gz
  https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/<chrom>.fa.gz

Usage: python3 fig_reading_leakage.py [--cache DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

PEAK_URL = "https://www.encodeproject.org/files/ENCFF072BUT/@@download/ENCFF072BUT.bed.gz"
CHROM_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{c}.fa.gz"

TRAIN_CHROMS = ["chr1", "chr2", "chr19", "chr21", "chr22"]
TEST_CHROM = "chr8"
CHROMS = TRAIN_CHROMS + [TEST_CHROM]

WINDOW = 200          # bp per window
TILE_OFFSETS = (-40, 0, 40)
NEG_SHIFT = 10_000    # bp from summit to the matched background window
K = 6                 # k-mer length
N_FEATURES_SELECTED = 300
SEED = 11

BASE_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


# ---------------------------------------------------------------- data access

def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-sS", "-L", "-o", str(tmp), url], check=True)
    tmp.rename(dest)
    return dest


def read_chromosome(path: Path) -> str:
    """Return the sequence of a single-record UCSC chromosome FASTA, uppercased."""
    chunks = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line[0] == ">":
                continue
            chunks.append(line.strip())
    return "".join(chunks).upper()


def read_peaks(path: Path) -> dict[str, list[tuple[int, float]]]:
    """narrowPeak -> {chrom: [(summit_position, signal_value), ...]}."""
    peaks: dict[str, list[tuple[int, float]]] = {c: [] for c in CHROMS}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            chrom = f[0]
            if chrom not in peaks:
                continue
            start, offset = int(f[1]), int(f[9])
            peaks[chrom].append((start + offset, float(f[6])))
    for chrom in peaks:
        peaks[chrom].sort()
    return peaks


# ------------------------------------------------------------------- features

def kmer_index(k: int) -> tuple[np.ndarray, int]:
    """Map each k-mer id to a column, collapsing reverse-complement pairs."""
    n = 4 ** k
    comp = np.empty(n, dtype=np.int64)
    for code in range(n):
        rc, rest = 0, code
        for _ in range(k):
            rc = (rc << 2) | (3 - (rest & 3))
            rest >>= 2
        comp[code] = rc
    canonical = np.minimum(np.arange(n), comp)
    uniq, col = np.unique(canonical, return_inverse=True)
    return col, len(uniq)


COL, N_COLS = kmer_index(K)


def encode(seq: str) -> np.ndarray | None:
    """200 bp string -> k-mer frequency vector, or None if it holds an N."""
    arr = np.frombuffer(seq.encode(), dtype=np.uint8)
    codes = np.full(arr.shape, -1, dtype=np.int64)
    for base, value in BASE_CODE.items():
        codes[arr == ord(base)] = value
    if (codes < 0).any():
        return None
    ids = np.zeros(len(seq) - K + 1, dtype=np.int64)
    for i in range(K):
        ids = (ids << 2) | codes[i : len(seq) - K + 1 + i]
    counts = np.bincount(COL[ids], minlength=N_COLS).astype(np.float32)
    return counts / counts.sum()


def gc_fraction(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq)


# ----------------------------------------------------------------- assembling

def overlaps_any_peak(summits: np.ndarray, lo: int, hi: int, pad: int = 1000) -> bool:
    """True if any peak summit sits within `pad` of the interval [lo, hi)."""
    idx = int(np.searchsorted(summits, lo - pad))
    return idx < len(summits) and summits[idx] <= hi + pad


def build_table(cache: Path) -> dict:
    peak_file = fetch(PEAK_URL, cache / "ENCFF072BUT.bed.gz")
    peaks = read_peaks(peak_file)

    rows_x, rows_y, rows_group, rows_chrom, rows_gc = [], [], [], [], []
    group_id = 0
    per_chrom_peaks = {}

    for chrom in CHROMS:
        fasta = fetch(CHROM_URL.format(c=chrom), cache / f"{chrom}.fa.gz")
        seq = read_chromosome(fasta)
        summit_positions = np.array([s for s, _ in peaks[chrom]])
        kept = 0
        for summit, _signal in peaks[chrom]:
            neg_center = summit + NEG_SHIFT
            if overlaps_any_peak(summit_positions, neg_center - WINDOW, neg_center + WINDOW):
                continue
            windows = []
            ok = True
            for label, center in ((1, summit), (0, neg_center)):
                for offset in TILE_OFFSETS:
                    lo = center + offset - WINDOW // 2
                    hi = lo + WINDOW
                    if lo < 0 or hi > len(seq):
                        ok = False
                        break
                    piece = seq[lo:hi]
                    vec = encode(piece)
                    if vec is None:
                        ok = False
                        break
                    windows.append((label, vec, gc_fraction(piece)))
                if not ok:
                    break
            if not ok:
                continue
            for label, vec, gc in windows:
                rows_x.append(vec)
                rows_y.append(label)
                rows_group.append(group_id)
                rows_chrom.append(chrom)
                rows_gc.append(gc)
            group_id += 1
            kept += 1
        per_chrom_peaks[chrom] = kept
        del seq
        print(f"  {chrom}: {kept} peaks kept of {len(summit_positions)}", file=sys.stderr)

    return {
        "X": np.vstack(rows_x),
        "y": np.array(rows_y, dtype=np.int8),
        "group": np.array(rows_group),
        "chrom": np.array(rows_chrom),
        "gc": np.array(rows_gc, dtype=np.float64),
        "peaks_per_chrom": per_chrom_peaks,
    }


# ----------------------------------------------------------------- evaluation

def fit_and_score(X, y, train, test, feature_cols=None) -> dict:
    Xtr, Xte = X[train], X[test]
    if feature_cols is not None:
        Xtr, Xte = Xtr[:, feature_cols], Xte[:, feature_cols]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    model = LogisticRegression(max_iter=3000, solver="lbfgs", random_state=SEED)
    model.fit((Xtr - mu) / sd, y[train])
    scores = model.decision_function((Xte - mu) / sd)
    return {
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "auroc": float(roc_auc_score(y[test], scores)),
        "auprc": float(average_precision_score(y[test], scores)),
    }


def nearest_neighbor_score(X, y, train, test, rng, max_test: int = 6000) -> dict:
    """1-nearest-neighbor on cosine similarity: the purest memorizer.

    The score for a test window is (similarity to its most similar training
    positive) minus (similarity to its most similar training negative).
    """
    test_idx = np.flatnonzero(test)
    if len(test_idx) > max_test:
        test_idx = rng.permutation(test_idx)[:max_test]
    norm = lambda M: M / np.linalg.norm(M, axis=1, keepdims=True)
    A = norm(X[test_idx])
    P = norm(X[train & (y == 1)])
    N = norm(X[train & (y == 0)])
    scores = np.empty(len(A))
    for i in range(0, len(A), 256):
        block = A[i : i + 256]
        scores[i : i + 256] = (block @ P.T).max(1) - (block @ N.T).max(1)
    return {
        "n_test": int(len(test_idx)),
        "auroc": float(roc_auc_score(y[test_idx], scores)),
        "auprc": float(average_precision_score(y[test_idx], scores)),
    }


def top_features(X, y, rows, n: int) -> np.ndarray:
    """Indices of the n features with the largest |t| between classes on `rows`."""
    pos = X[rows & (y == 1)]
    neg = X[rows & (y == 0)]
    num = pos.mean(0) - neg.mean(0)
    den = np.sqrt(pos.var(0) / len(pos) + neg.var(0) / len(neg))
    den[den == 0] = np.inf
    return np.argsort(-np.abs(num / den))[:n]


def mean_max_similarity(X, rows_a, rows_b, chunk: int = 512) -> float:
    """Mean over rows_a of the cosine similarity to its nearest row in rows_b."""
    A = X[rows_a]
    B = X[rows_b]
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    best = np.empty(len(A))
    for i in range(0, len(A), chunk):
        best[i : i + chunk] = (A[i : i + chunk] @ B.T).max(axis=1)
    return float(best.mean())


# ---------------------------------------------------------------------- figure

def write_svg(results: dict, path: Path) -> None:
    splits = ["tiled_random", "peak_grouped", "chrom_holdout"]
    labels = [
        "random split of tiles",
        "split by peak, chromosomes mixed",
        "chromosome held out",
    ]
    series = [
        ("logistic regression", "", [results[k]["auprc"] for k in splits],
         "var(--ok-blue, #0072B2)"),
        ("1-nearest-neighbor", "url(#hatch)", [results["nn_" + k]["auprc"] for k in splits],
         "var(--ok-vermil, #d55e00)"),
    ]
    left, top, bar_h, pair_gap, row_gap = 250, 52, 20, 4, 24
    scale = 400
    rows = len(splits)
    height = top + rows * (2 * bar_h + pair_gap + row_gap) + 18
    width = 760
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" width="100%">',
        "<defs><pattern id='hatch' width='6' height='6' patternUnits='userSpaceOnUse' "
        "patternTransform='rotate(45)'><rect width='6' height='6' "
        "fill='var(--ok-vermil, #d55e00)'/><line x1='0' y1='0' x2='0' y2='6' "
        "stroke='currentColor' stroke-opacity='0.45' stroke-width='3'/>"
        "</pattern></defs>",
        '<style>text{font-family:system-ui,sans-serif;fill:currentColor}</style>',
    ]
    axis_bottom = top + rows * (2 * bar_h + pair_gap + row_gap) - row_gap
    for frac in (0.5, 0.75, 1.0):
        x = left + (frac - 0.5) / 0.5 * scale
        parts.append(
            f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" y2="{axis_bottom}" '
            f'stroke="currentColor" stroke-opacity="0.22" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{axis_bottom + 17}" font-size="12" '
            f'text-anchor="middle" opacity="0.7">{frac:.2f}</text>'
        )
    # legend
    for j, (name, pattern, _vals, color) in enumerate(series):
        x = left + j * 180
        fill = pattern or color
        parts.append(
            f'<rect x="{x}" y="{top - 38}" width="16" height="12" fill="{fill}" rx="2"/>'
        )
        parts.append(f'<text x="{x + 22}" y="{top - 27}" font-size="12">{name}</text>')
    for i, lab in enumerate(labels):
        y0 = top + i * (2 * bar_h + pair_gap + row_gap)
        parts.append(
            f'<text x="{left - 14}" y="{y0 + bar_h + 4}" font-size="13" '
            f'text-anchor="end">{lab}</text>'
        )
        for j, (_name, pattern, vals, color) in enumerate(series):
            v = vals[i]
            y = y0 + j * (bar_h + pair_gap)
            w = max((v - 0.5) / 0.5, 0.0) * scale
            parts.append(
                f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="2" '
                f'fill="{pattern or color}"/>'
            )
            parts.append(
                f'<text x="{left + w + 8:.1f}" y="{y + bar_h - 5}" font-size="12.5" '
                f'font-weight="600">{v:.3f}</text>'
            )
    parts.append(
        f'<text x="{left + scale / 2:.1f}" y="{height - 2}" font-size="12" '
        f'text-anchor="middle" opacity="0.7">'
        f'auPRC on a balanced test set (axis starts at 0.50, the baseline)</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


# ------------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    default_cache = Path(os.environ.get("TMPDIR", "/tmp")) / "ml-dl-course-cache"
    ap.add_argument("--cache", type=Path, default=default_cache)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "_generated")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("building window table", file=sys.stderr)
    table = build_table(args.cache)
    X, y, group, chrom = table["X"], table["y"], table["group"], table["chrom"]
    print(f"  {X.shape[0]} windows, {X.shape[1]} features", file=sys.stderr)

    rng = np.random.default_rng(SEED)
    results: dict[str, dict] = {}

    # 1. random split of tiles: sibling tiles of one peak land on both sides
    perm = rng.permutation(len(y))
    half = len(y) // 2
    train = np.zeros(len(y), bool)
    train[perm[:half]] = True
    results["tiled_random"] = fit_and_score(X, y, train, ~train)

    # 2. split by peak, chromosomes still mixed
    uniq_groups = np.unique(group)
    chosen = rng.permutation(uniq_groups)[: len(uniq_groups) // 2]
    train_g = np.isin(group, chosen)
    results["peak_grouped"] = fit_and_score(X, y, train_g, ~train_g)

    # 3. chromosome holdout
    train_c = np.isin(chrom, TRAIN_CHROMS)
    test_c = chrom == TEST_CHROM
    results["chrom_holdout"] = fit_and_score(X, y, train_c, test_c)

    # 4. chromosome holdout, features chosen on train and test together
    all_rows = train_c | test_c
    cols_leaky = top_features(X, y, all_rows, N_FEATURES_SELECTED)
    cols_clean = top_features(X, y, train_c, N_FEATURES_SELECTED)
    results["chrom_holdout_pooled_fs"] = fit_and_score(X, y, train_c, test_c, cols_leaky)
    results["chrom_holdout_train_fs"] = fit_and_score(X, y, train_c, test_c, cols_clean)
    results["feature_overlap"] = int(len(np.intersect1d(cols_leaky, cols_clean)))

    # the same three splits scored by a pure memorizer
    results["nn_tiled_random"] = nearest_neighbor_score(X, y, train, ~train, rng)
    results["nn_peak_grouped"] = nearest_neighbor_score(X, y, train_g, ~train_g, rng)
    results["nn_chrom_holdout"] = nearest_neighbor_score(X, y, train_c, test_c, rng)

    # how similar is a test window to its nearest training window
    pos = y == 1
    results["similarity"] = {
        "tiled_random": mean_max_similarity(X, (~train) & pos, train & pos),
        "peak_grouped": mean_max_similarity(X, (~train_g) & pos, train_g & pos),
        "chrom_holdout": mean_max_similarity(X, test_c & pos, train_c & pos),
    }

    # GC separation, used on the negative-sets page
    results["gc"] = {
        "positive_mean": float(table["gc"][y == 1].mean()),
        "negative_mean": float(table["gc"][y == 0].mean()),
        "auroc_gc_only": float(roc_auc_score(y, table["gc"])),
    }

    results["setup"] = {
        "peak_file": "ENCFF072BUT (ENCODE HCT116 CTCF conservative IDR thresholded peaks)",
        "genome": "hg38, UCSC per-chromosome FASTA",
        "train_chroms": TRAIN_CHROMS,
        "test_chrom": TEST_CHROM,
        "window_bp": WINDOW,
        "tile_offsets": list(TILE_OFFSETS),
        "negative_shift_bp": NEG_SHIFT,
        "k": K,
        "n_features": int(X.shape[1]),
        "n_windows": int(X.shape[0]),
        "n_peaks_used": int(len(uniq_groups)),
        "peaks_per_chrom": table["peaks_per_chrom"],
        "model": "L2 logistic regression, C=1.0, lbfgs",
        "seed": SEED,
        "n_features_selected": N_FEATURES_SELECTED,
    }

    (args.out / "reading_leakage.json").write_text(json.dumps(results, indent=2) + "\n")
    write_svg(results, args.out / "reading_leakage.svg")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
