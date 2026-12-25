#!/usr/bin/env python3
"""Show how far the negative set alone decides a sequence classification result.

Positives are 200 bp windows on ENCODE HCT116 CTCF IDR peak summits
(ENCFF072BUT) from hg38 chr1 (train) and chr8 (test). The same positives are
paired with five different negative sets:

  random_genomic  200 bp windows drawn uniformly from the chromosome, away
                  from every peak in the file
  flanking        windows 10 kb from the same summit, away from every peak
  mono_shuffle    the positive sequence with its bases shuffled
  dinuc_shuffle   the positive sequence shuffled so that every dinucleotide
                  count is preserved (Altschul-Erikson Eulerian-path shuffle)
  gc_matched      random genomic windows chosen to match the GC distribution
                  of the positives, binned to 0.02

Three models are scored on each: GC fraction alone, repeat fraction alone
(the UCSC soft-mask, i.e. lowercase bases), and L2 logistic regression on
reverse-complement collapsed 6-mer frequencies. Training is on chr1 and
scoring on chr8 throughout. The 6-mer model's chr8 scores are also re-scored
after thinning the positives to 1:1000, to show what the same scores look
like when the class ratio matches a genome scan.

Writes _generated/reading_negatives.json and _generated/reading_negatives.svg.

Usage: python3 fig_reading_negatives.py [--cache DIR] [--out DIR]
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
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

PEAK_URL = "https://www.encodeproject.org/files/ENCFF072BUT/@@download/ENCFF072BUT.bed.gz"
CHROM_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{c}.fa.gz"

TRAIN_CHROM = "chr1"
TEST_CHROM = "chr8"
WINDOW = 200
NEG_SHIFT = 10_000
K = 6
SEED = 23
IMBALANCE = 1000  # one positive per this many negatives, for the re-scoring
NEG_SETS = ["random_genomic", "flanking", "mono_shuffle", "dinuc_shuffle", "gc_matched"]

BASE_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-sS", "-L", "-o", str(tmp), url], check=True)
    tmp.rename(dest)
    return dest


def read_chromosome(path: Path) -> str:
    """Chromosome sequence with UCSC soft-masking kept (lowercase = repeat)."""
    chunks = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line[0] == ">":
                continue
            chunks.append(line.strip())
    return "".join(chunks)


def read_summits(path: Path, chrom: str) -> np.ndarray:
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[0] == chrom:
                out.append(int(f[1]) + int(f[9]))
    return np.array(sorted(out))


def kmer_columns(k: int) -> tuple[np.ndarray, int]:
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


COL, N_COLS = kmer_columns(K)


def encode(seq: str) -> np.ndarray | None:
    arr = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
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
    up = seq.upper()
    return (up.count("G") + up.count("C")) / len(seq)


def repeat_fraction(seq: str) -> float:
    """Fraction of bases UCSC soft-masked as repetitive, i.e. written lowercase."""
    return sum(1 for c in seq if c.islower()) / len(seq)


def dinuc_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Altschul-Erikson shuffle: same dinucleotide counts, same first/last base."""
    seq = seq.upper()
    letters = sorted(set(seq))
    edges = {a: [] for a in letters}
    for a, b in zip(seq, seq[1:]):
        edges[a].append(b)
    last = seq[-1]
    # pick a last-edge per vertex so the chosen edges form a tree into `last`
    while True:
        last_edge = {}
        for a in letters:
            if a != last:
                last_edge[a] = edges[a][rng.integers(len(edges[a]))]
        seen = set()
        ok = True
        for a in letters:
            if a == last:
                continue
            node, path = a, set()
            while node != last:
                if node in path:
                    ok = False
                    break
                path.add(node)
                node = last_edge[node]
            if not ok:
                break
            seen |= path
        if ok:
            break
    pools = {}
    for a in letters:
        rest = list(edges[a])
        if a in last_edge:
            rest.remove(last_edge[a])
        rng.shuffle(rest)
        if a in last_edge:
            rest.append(last_edge[a])
        pools[a] = rest
    out = [seq[0]]
    node = seq[0]
    for _ in range(len(seq) - 1):
        node = pools[node].pop(0)
        out.append(node)
    return "".join(out)


def mono_shuffle(seq: str, rng: np.random.Generator) -> str:
    chars = list(seq.upper())
    rng.shuffle(chars)
    return "".join(chars)


def collect(chrom: str, cache: Path, rng: np.random.Generator) -> dict:
    """Build positives and all five negative sets for one chromosome."""
    peak_file = fetch(PEAK_URL, cache / "ENCFF072BUT.bed.gz")
    summits = read_summits(peak_file, chrom)
    seq = read_chromosome(fetch(CHROM_URL.format(c=chrom), cache / f"{chrom}.fa.gz"))

    def clean(lo: int) -> str | None:
        if lo < 0 or lo + WINDOW > len(seq):
            return None
        piece = seq[lo : lo + WINDOW]
        return None if "N" in piece.upper() else piece

    def far_from_peaks(center: int, pad: int = 1000) -> bool:
        i = int(np.searchsorted(summits, center - WINDOW - pad))
        return not (i < len(summits) and summits[i] <= center + WINDOW + pad)

    positives, flanking = [], []
    for summit in summits:
        pos = clean(summit - WINDOW // 2)
        neg_center = summit + NEG_SHIFT
        neg = clean(neg_center - WINDOW // 2) if far_from_peaks(neg_center) else None
        if pos is None or neg is None:
            continue
        positives.append(pos)
        flanking.append(neg)

    n = len(positives)
    # one pool of random peak-free windows, used both as-is and GC-matched
    pool: list[str] = []
    want = 40 * n
    while len(pool) < want:
        centers = rng.integers(WINDOW, len(seq) - WINDOW, size=want)
        for center in centers:
            center = int(center)
            if not far_from_peaks(center):
                continue
            piece = clean(center - WINDOW // 2)
            if piece is not None:
                pool.append(piece)
            if len(pool) >= want:
                break
    random_genomic = pool[:n]

    pool_gc = np.array([gc_fraction(s) for s in pool])
    pool_bin = (pool_gc / 0.02).astype(int)
    need = np.bincount((np.array([gc_fraction(p) for p in positives]) / 0.02).astype(int),
                       minlength=51)
    gc_matched = []
    for b, k in enumerate(need):
        if k == 0:
            continue
        candidates = np.flatnonzero(pool_bin == b)
        take = rng.permutation(candidates)[:k]
        gc_matched.extend(pool[i] for i in take)

    return {
        "positives": positives,
        "random_genomic": random_genomic,
        "flanking": flanking,
        "mono_shuffle": [mono_shuffle(p, rng) for p in positives],
        "dinuc_shuffle": [dinuc_shuffle(p, rng) for p in positives],
        "gc_matched": gc_matched,
    }


def featurize(seqs: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, gc, rep = [], [], []
    for s in seqs:
        v = encode(s)
        if v is None:
            continue
        rows.append(v)
        gc.append(gc_fraction(s))
        rep.append(repeat_fraction(s))
    return np.vstack(rows), np.array(gc), np.array(rep)


def auprc_at_prevalence(y_true, scores, prevalence: float) -> float:
    """Average precision the same scores would give at a different class ratio.

    auROC does not move when the prevalence changes, so the ROC curve measured
    on a balanced test set carries over. Precision at a threshold is
    p*TPR / (p*TPR + (1-p)*FPR), which turns that ROC curve into the precision-
    recall curve for any prevalence p. No resampling and no thrown-away data.
    """
    fpr, tpr, _ = roc_curve(y_true, scores)
    p = prevalence
    denom = p * tpr + (1 - p) * fpr
    precision = np.divide(p * tpr, denom, out=np.ones_like(tpr), where=denom > 0)
    return float(np.sum(np.diff(tpr) * precision[1:]))


def write_svg(results: dict, path: Path) -> None:
    rows = [
        ("random genomic", "random_genomic"),
        ("flanking (+10 kb)", "flanking"),
        ("GC-matched", "gc_matched"),
        ("mononucleotide shuffle", "mono_shuffle"),
        ("dinucleotide shuffle", "dinuc_shuffle"),
    ]
    left, top, bar_h, pair_gap, row_gap = 210, 54, 17, 3, 20
    scale = 430
    width = 760
    height = top + len(rows) * (2 * bar_h + pair_gap + row_gap) + 16
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" width="100%">',
        '<style>text{font-family:system-ui,sans-serif;fill:currentColor}</style>',
    ]
    axis_bottom = top + len(rows) * (2 * bar_h + pair_gap + row_gap) - row_gap
    for frac in (0.5, 0.75, 1.0):
        x = left + (frac - 0.5) / 0.5 * scale
        parts.append(
            f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" y2="{axis_bottom}" '
            f'stroke="currentColor" stroke-opacity="0.22" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{axis_bottom + 16}" font-size="12" '
            f'text-anchor="middle" opacity="0.7">{frac:.2f}</text>'
        )
    legend = [("GC fraction alone", "var(--ok-orange, #E69F00)"),
              ("6-mer logistic regression", "var(--ok-blue, #0072B2)")]
    for j, (name, color) in enumerate(legend):
        x = left + j * 200
        parts.append(f'<rect x="{x}" y="{top - 40}" width="16" height="11" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{x + 22}" y="{top - 30}" font-size="12">{name}</text>')
    for i, (label, key) in enumerate(rows):
        y0 = top + i * (2 * bar_h + pair_gap + row_gap)
        parts.append(
            f'<text x="{left - 12}" y="{y0 + bar_h + 2}" font-size="13" '
            f'text-anchor="end">{label}</text>'
        )
        pair = [
            (results[key]["gc_only"]["auroc"], "var(--ok-orange, #E69F00)"),
            (results[key]["kmer"]["auroc"], "var(--ok-blue, #0072B2)"),
        ]
        for j, (v, color) in enumerate(pair):
            y = y0 + j * (bar_h + pair_gap)
            w = max((v - 0.5) / 0.5, 0.0) * scale
            parts.append(
                f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="2" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{left + w + 7:.1f}" y="{y + bar_h - 4}" font-size="12" '
                f'font-weight="600">{v:.3f}</text>'
            )
    parts.append(
        f'<text x="{left + scale / 2:.1f}" y="{height - 1}" font-size="12" '
        f'text-anchor="middle" opacity="0.7">'
        f'auROC on held-out chr8 (axis starts at 0.50, the chance line)</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    default_cache = Path(os.environ.get("TMPDIR", "/tmp")) / "ml-dl-course-cache"
    ap.add_argument("--cache", type=Path, default=default_cache)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "_generated")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    print(f"collecting {TRAIN_CHROM}", file=sys.stderr)
    train_seqs = collect(TRAIN_CHROM, args.cache, rng)
    print(f"collecting {TEST_CHROM}", file=sys.stderr)
    test_seqs = collect(TEST_CHROM, args.cache, rng)

    pos_tr = featurize(train_seqs["positives"])
    pos_te = featurize(test_seqs["positives"])

    results: dict = {
        "setup": {
            "peak_file": "ENCFF072BUT (ENCODE HCT116 CTCF conservative IDR thresholded peaks)",
            "genome": "hg38, UCSC per-chromosome FASTA, soft-masking kept",
            "train_chrom": TRAIN_CHROM,
            "test_chrom": TEST_CHROM,
            "window_bp": WINDOW,
            "k": K,
            "n_features": int(N_COLS),
            "n_positives_train": int(len(pos_tr[1])),
            "n_positives_test": int(len(pos_te[1])),
            "model": "L2 logistic regression, lbfgs, scikit-learn defaults",
            "seed": SEED,
            "imbalance_ratio": IMBALANCE,
        }
    }

    for name in NEG_SETS:
        neg_tr = featurize(train_seqs[name])
        neg_te = featurize(test_seqs[name])
        Xtr = np.vstack([pos_tr[0], neg_tr[0]])
        ytr = np.r_[np.ones(len(pos_tr[0])), np.zeros(len(neg_tr[0]))]
        Xte = np.vstack([pos_te[0], neg_te[0]])
        yte = np.r_[np.ones(len(pos_te[0])), np.zeros(len(neg_te[0]))]
        gc_te = np.r_[pos_te[1], neg_te[1]]
        rep_te = np.r_[pos_te[2], neg_te[2]]

        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        model = LogisticRegression(max_iter=3000, solver="lbfgs", random_state=SEED)
        model.fit((Xtr - mu) / sd, ytr)
        scores = model.decision_function((Xte - mu) / sd)

        results[name] = {
            "n_negatives_train": int(len(neg_tr[0])),
            "n_negatives_test": int(len(neg_te[0])),
            "gc_mean_positive": float(pos_te[1].mean()),
            "gc_mean_negative": float(neg_te[1].mean()),
            "repeat_mean_positive": float(pos_te[2].mean()),
            "repeat_mean_negative": float(neg_te[2].mean()),
            "gc_only": {"auroc": float(roc_auc_score(yte, gc_te))},
            "repeat_only": {"auroc": float(roc_auc_score(yte, -rep_te))},
            "kmer": {
                "auroc": float(roc_auc_score(yte, scores)),
                "auprc": float(average_precision_score(yte, scores)),
            },
            "kmer_at_imbalance": {
                "prevalence": 1.0 / IMBALANCE,
                "auroc": float(roc_auc_score(yte, scores)),
                "auprc": auprc_at_prevalence(yte, scores, 1.0 / IMBALANCE),
                "baseline_auprc": 1.0 / IMBALANCE,
            },
        }
        print(f"  {name}: done", file=sys.stderr)

    (args.out / "reading_negatives.json").write_text(json.dumps(results, indent=2) + "\n")
    write_svg(results, args.out / "reading_negatives.svg")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
