#!/usr/bin/env python3
"""Shared real sequence dataset for classical/02 (trees) and classical/03 (SVM).

Positives: ENCODE HCT116 CTCF IDR peaks (ENCFF072BUT) on chr8, 200 bp windows
centered on each peak's own summit offset.
Negatives: chr8 windows that overlap no peak in that file, GC-matched to the
positives in 2-percent bins, so GC content alone cannot separate the classes.
Sequence: hg38 chr8 from UCSC.

The train/test split is positional, not random: windows whose center is below
chr8:90,000,000 train, the rest test. A random split would let two halves of
the same CTCF site land on both sides.

Features: counts of every 4-mer, collapsed with its reverse complement, so a
window gets one number per strand-agnostic 4-mer, plus GC fraction.

Nothing here is simulated. Everything is cached under $CLASSICAL_CACHE
(default /tmp/classical-encode-rna) after the first run.
"""

from __future__ import annotations

import gzip
import itertools
import os
import urllib.request
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("CLASSICAL_CACHE", "/tmp/classical-encode-rna"))
PEAKS = "https://www.encodeproject.org/files/ENCFF072BUT/@@download/ENCFF072BUT.bed.gz"
CHR8 = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr8.fa.gz"

WINDOW = 200
SPLIT_AT = 90_000_000
SEED = 7
COMP = str.maketrans("ACGTN", "TGCAN")


def _download(url: str, name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    if not p.exists() or p.stat().st_size == 0:
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, p)
    return p


def chr8_sequence() -> str:
    p = _download(CHR8, "chr8.fa.gz")
    with gzip.open(p, "rt") as fh:
        fh.readline()
        return "".join(line.strip() for line in fh).upper()


def ctcf_summits() -> list[int]:
    """chr8 CTCF peak summits, 0-based."""
    p = _download(PEAKS, "ENCFF072BUT.bed.gz")
    out = []
    with gzip.open(p, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[0] != "chr8":
                continue
            out.append(int(f[1]) + int(f[9]))
    return sorted(out)


def peak_intervals() -> list[tuple[int, int]]:
    p = _download(PEAKS, "ENCFF072BUT.bed.gz")
    out = []
    with gzip.open(p, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[0] == "chr8":
                out.append((int(f[1]), int(f[2])))
    return sorted(out)


def kmer_names(k: int = 4) -> list[str]:
    """Canonical k-mers: the lexicographically smaller of each k-mer and its
    reverse complement."""
    seen = {}
    for t in itertools.product("ACGT", repeat=k):
        s = "".join(t)
        rc = s.translate(COMP)[::-1]
        seen[min(s, rc)] = True
    return sorted(seen)


def count_kmers(seqs: list[str], k: int = 4) -> np.ndarray:
    names = kmer_names(k)
    idx = {}
    for i, s in enumerate(names):
        idx[s] = i
        idx[s.translate(COMP)[::-1]] = i
    X = np.zeros((len(seqs), len(names)), dtype=np.float32)
    for r, seq in enumerate(seqs):
        for i in range(len(seq) - k + 1):
            j = idx.get(seq[i:i + k])
            if j is not None:
                X[r, j] += 1
    return X


def gc_fraction(seqs: list[str]) -> np.ndarray:
    return np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs])


def build():
    """Returns a dict with sequences, labels, centers, features and the split."""
    npz = CACHE / f"ctcf_chr8_{WINDOW}bp_k4.npz"
    fa = CACHE / f"ctcf_chr8_{WINDOW}bp_seqs.txt"
    if npz.exists() and fa.exists():
        d = np.load(npz, allow_pickle=True)
        seqs = fa.read_text().split()
        return {"seqs": seqs, "y": d["y"], "centers": d["centers"],
                "X": d["X"], "gc": d["gc"], "kmers": list(d["kmers"]),
                "is_train": d["is_train"]}

    seq = chr8_sequence()
    half = WINDOW // 2
    summits = ctcf_summits()
    intervals = peak_intervals()

    pos_seqs, pos_centers = [], []
    for s in summits:
        a, b = s - half, s + half
        if a < 0 or b > len(seq):
            continue
        w = seq[a:b]
        if "N" in w:
            continue
        pos_seqs.append(w)
        pos_centers.append(s)

    # Candidate negatives: a regular grid over chr8, no peak overlap, no N.
    starts = np.array([iv[0] for iv in intervals])
    ends = np.array([iv[1] for iv in intervals])

    def overlaps_peak(a, b):
        i = np.searchsorted(starts, b)
        lo = max(0, i - 8)
        return bool(np.any((starts[lo:i] < b) & (ends[lo:i] > a)))

    rng = np.random.default_rng(SEED)
    cand_seqs, cand_centers = [], []
    for c in range(half, len(seq) - half, 2000):
        a, b = c - half, c + half
        if overlaps_peak(a - 1000, b + 1000):
            continue
        w = seq[a:b]
        if "N" in w:
            continue
        cand_seqs.append(w)
        cand_centers.append(c)

    # GC-match negatives to positives, 2% bins, one negative per positive.
    pos_gc = gc_fraction(pos_seqs)
    cand_gc = gc_fraction(cand_seqs)
    bins = np.arange(0, 1.02, 0.02)
    pos_bin = np.digitize(pos_gc, bins)
    cand_bin = np.digitize(cand_gc, bins)
    pool = {}
    for i, b in enumerate(cand_bin):
        pool.setdefault(b, []).append(i)
    for v in pool.values():
        rng.shuffle(v)
    neg_idx = []
    for b in pos_bin:
        for d in (0, 1, -1, 2, -2, 3, -3):
            if pool.get(b + d):
                neg_idx.append(pool[b + d].pop())
                break
    neg_seqs = [cand_seqs[i] for i in neg_idx]
    neg_centers = [cand_centers[i] for i in neg_idx]

    seqs = pos_seqs + neg_seqs
    centers = np.array(pos_centers + neg_centers)
    y = np.array([1] * len(pos_seqs) + [0] * len(neg_seqs))
    X = count_kmers(seqs, 4)
    gc = gc_fraction(seqs)
    is_train = centers < SPLIT_AT

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, y=y, centers=centers, X=X, gc=gc,
                        kmers=np.array(kmer_names(4)), is_train=is_train)
    fa.write_text("\n".join(seqs) + "\n")
    return {"seqs": seqs, "y": y, "centers": centers, "X": X, "gc": gc,
            "kmers": kmer_names(4), "is_train": is_train}


if __name__ == "__main__":
    d = build()
    print("windows:", len(d["seqs"]),
          "positive:", int(d["y"].sum()),
          "train:", int(d["is_train"].sum()),
          "test:", int((~d["is_train"]).sum()),
          "features:", d["X"].shape[1])
    print("median GC positives:", round(float(np.median(d['gc'][d['y'] == 1])), 4),
          "negatives:", round(float(np.median(d['gc'][d['y'] == 0])), 4))
