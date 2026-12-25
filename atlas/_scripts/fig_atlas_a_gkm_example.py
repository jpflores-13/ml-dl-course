#!/usr/bin/env python3
"""Worked gapped k-mer example for atlas/gkmsvm.qmd.

Teaching example. Counts how many gapped k-mers two short l-mers share, for the
gkm-kernel feature definition of Ghandi et al. 2014 (PLoS Comput Biol
10:e1003711): a feature is an l-mer with l-k gap positions, and only the k
informative positions must match.

Writes atlas/_generated/gkm_example.json.
"""
import json
from itertools import combinations
from pathlib import Path

L, K = 6, 4


def gapped_kmers(word, l=L, k=K):
    """Every (informative-position-set, informative-letters) feature of `word`."""
    feats = set()
    for pos in combinations(range(l), k):
        feats.add((pos, tuple(word[i] for i in pos)))
    return feats


def main():
    a, b = "ACGTGA", "ACGTCA"
    fa, fb = gapped_kmers(a), gapped_kmers(b)
    shared = fa & fb
    mismatches = sum(1 for x, y in zip(a, b) if x != y)

    out = {
        "l": L,
        "k": K,
        "word_a": a,
        "word_b": b,
        "mismatches_between_words": mismatches,
        "position_sets": len(list(combinations(range(L), K))),
        "features_per_word": len(fa),
        "shared_features": len(shared),
        "distinct_gapped_kmers_total": len(list(combinations(range(L), K))) * 4 ** K,
        "distinct_lmers_total": 4 ** L,
        "exact_kmer_shared": 1 if a == b else 0,
    }

    gen = Path(__file__).resolve().parents[1] / "_generated"
    gen.mkdir(exist_ok=True)
    (gen / "gkm_example.json").write_text(json.dumps(out, indent=2) + "\n")
    for key, value in out.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
