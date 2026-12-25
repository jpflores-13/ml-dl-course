#!/usr/bin/env python3
"""Four attribution methods on a model whose answer we know exactly.

A position weight matrix scanner is a linear model on one-hot DNA, so every
attribution method can be worked out in closed form and compared against the
truth. The "model" here is JASPAR MA0139.1 (CTCF); the input is the best
match to it in a real hg38 chr8 sequence window taken from the course data.

For the best-hit window the script computes, per position:

  saliency        the gradient of the score with respect to the one-hot input,
                  summarized as the largest entry of the column
  grad_x_input    gradient times input, i.e. the matrix entry of the base that
                  is actually there
  ism_mean        score(reference) minus the mean score over the three single
                  base substitutions
  ism_max         score(reference) minus the best of the three substitutions

and checks the exact identity ism_mean = grad_x_input - mean(alternatives),
which is what makes the choice of reference a choice and not a detail.

Writes _generated/reading_attribution.json and
_generated/reading_attribution.svg.

Usage: python3 fig_reading_attribution.py [--out DIR] [--fasta PATH]
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np

JASPAR_URL = "https://jaspar.elixir.no/api/v1/matrix/MA0139.1/?format=json"
DEFAULT_FASTA = Path("/home/user/snakemake-course/data/reference/chr8_course.fa.gz")
# a region inside the course window (chr8:125,000,000-130,000,000, 1-based)
REGION_START = 127_730_000   # 0-based, near MYC
REGION_LEN = 20_000
BASES = "ACGT"
PSEUDOCOUNT = 0.25


def fetch_pfm(cache: Path) -> dict:
    path = cache / "MA0139.1.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sS", "-L", "-o", str(path), JASPAR_URL], check=True)
    return json.loads(path.read_text())


def build_pwm(pfm: dict) -> np.ndarray:
    """PFM -> log2 odds against a uniform background, shape (length, 4)."""
    counts = np.array([pfm["pfm"][b] for b in BASES], dtype=float).T
    totals = counts.sum(axis=1, keepdims=True)
    ppm = (counts + PSEUDOCOUNT) / (totals + 4 * PSEUDOCOUNT)
    return np.log2(ppm / 0.25)


def read_region(path: Path, start: int, length: int) -> str:
    seq = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line[0] == ">":
                continue
            seq.append(line.strip())
    whole = "".join(seq).upper()
    return whole[start : start + length]


def one_hot(seq: str) -> np.ndarray:
    m = np.zeros((len(seq), 4))
    for i, c in enumerate(seq):
        j = BASES.find(c)
        if j >= 0:
            m[i, j] = 1.0
    return m


def revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def best_hit(seq: str, pwm: np.ndarray) -> tuple[int, str, float, str]:
    """Highest-scoring window on either strand: (offset, strand, score, sequence)."""
    width = pwm.shape[0]
    best = (-1, "+", -np.inf, "")
    for strand, s in (("+", seq), ("-", revcomp(seq))):
        for i in range(len(s) - width + 1):
            piece = s[i : i + width]
            if any(c not in BASES for c in piece):
                continue
            score = float((one_hot(piece) * pwm).sum())
            if score > best[2]:
                best = (i, strand, score, piece)
    return best


def write_svg(res: dict, path: Path) -> None:
    seq = res["best_hit"]["sequence"]
    tracks = [
        ("gradient times input", res["per_position"]["grad_x_input"],
         "var(--ok-blue, #0072B2)"),
        ("ISM against the mean of the three alternatives", res["per_position"]["ism_mean"],
         "var(--ok-orange, #E69F00)"),
        ("ISM against the best alternative", res["per_position"]["ism_max"],
         "var(--ok-vermil, #d55e00)"),
    ]
    n = len(seq)
    cell, pad_left, pad_top = 30, 70, 26
    track_h, track_gap = 86, 40
    width = pad_left + n * cell + 30
    height = pad_top + len(tracks) * (track_h + track_gap)
    span = max(max(abs(v) for v in vals) for _, vals, _ in tracks)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" width="100%">',
        '<style>text{font-family:system-ui,sans-serif;fill:currentColor}'
        '.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}</style>',
    ]
    for t, (name, vals, color) in enumerate(tracks):
        top = pad_top + t * (track_h + track_gap)
        mid = top + track_h / 2
        parts.append(f'<text x="{pad_left}" y="{top - 8}" font-size="13">{name}</text>')
        parts.append(
            f'<line x1="{pad_left}" y1="{mid:.1f}" x2="{pad_left + n * cell}" '
            f'y2="{mid:.1f}" stroke="currentColor" stroke-opacity="0.45"/>'
        )
        for i, v in enumerate(vals):
            h = abs(v) / span * (track_h / 2 - 4)
            x = pad_left + i * cell + 4
            y = mid - h if v > 0 else mid
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell - 8}" height="{h:.1f}" '
                f'fill="{color}" rx="1"/>'
            )
            parts.append(
                f'<text x="{x + (cell - 8) / 2:.1f}" y="{top + track_h + 15}" '
                f'font-size="13" text-anchor="middle" class="mono">{seq[i]}</text>'
            )
        parts.append(
            f'<text x="{pad_left - 8}" y="{mid + 4:.1f}" font-size="11" '
            f'text-anchor="end" opacity="0.7">0</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "_generated")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/ml-dl-course-cache"))
    ap.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pfm = fetch_pfm(args.cache)
    pwm = build_pwm(pfm)
    region = read_region(args.fasta, REGION_START, REGION_LEN)
    offset, strand, score, piece = best_hit(region, pwm)

    x = one_hot(piece)
    width = pwm.shape[0]
    present = np.array([BASES.find(c) for c in piece])

    saliency = pwm.max(axis=1)                       # the gradient does not see the input
    grad_x_input = pwm[np.arange(width), present]

    # in-silico mutagenesis the long way: substitute, re-score, subtract
    ism_mean, ism_max = np.empty(width), np.empty(width)
    for i in range(width):
        alts = []
        for j in range(4):
            if j == present[i]:
                continue
            mutated = x.copy()
            mutated[i] = 0.0
            mutated[i, j] = 1.0
            alts.append(float((mutated * pwm).sum()))
        ism_mean[i] = score - float(np.mean(alts))
        ism_max[i] = score - float(np.max(alts))

    # for a linear model the closed form must agree exactly
    alt_mean = np.array(
        [pwm[i, [j for j in range(4) if j != present[i]]].mean() for i in range(width)]
    )
    identity_error = float(np.abs(ism_mean - (grad_x_input - alt_mean)).max())

    def rank(v):
        return list(map(int, np.argsort(-np.asarray(v))[:5] + 1))

    res = {
        "model": {
            "source": "JASPAR MA0139.1",
            "name": pfm.get("name"),
            "matrix_id": pfm.get("matrix_id"),
            "length": int(width),
            "background": "uniform 0.25",
            "pseudocount": PSEUDOCOUNT,
        },
        "input": {
            "fasta": str(args.fasta),
            "region_start_0based": REGION_START,
            "region_length": REGION_LEN,
        },
        "best_hit": {
            "offset_in_region": int(offset),
            "strand": strand,
            "score_bits": round(float(score), 4),
            "sequence": piece,
        },
        "per_position": {
            "saliency": [round(float(v), 4) for v in saliency],
            "grad_x_input": [round(float(v), 4) for v in grad_x_input],
            "ism_mean": [round(float(v), 4) for v in ism_mean],
            "ism_max": [round(float(v), 4) for v in ism_max],
        },
        "top5_positions": {
            "saliency": rank(saliency),
            "grad_x_input": rank(grad_x_input),
            "ism_mean": rank(ism_mean),
            "ism_max": rank(ism_max),
        },
        "spearman_with_ism_mean": {
            "saliency": float(np.corrcoef(
                np.argsort(np.argsort(saliency)), np.argsort(np.argsort(ism_mean)))[0, 1]),
            "grad_x_input": float(np.corrcoef(
                np.argsort(np.argsort(grad_x_input)), np.argsort(np.argsort(ism_mean)))[0, 1]),
            "ism_max": float(np.corrcoef(
                np.argsort(np.argsort(ism_max)), np.argsort(np.argsort(ism_mean)))[0, 1]),
        },
        "n_positions_sign_flip_mean_vs_max": int(
            np.sum(np.sign(ism_mean) != np.sign(ism_max))
        ),
        "identity_max_abs_error": identity_error,
    }

    (args.out / "reading_attribution.json").write_text(json.dumps(res, indent=2) + "\n")
    write_svg(res, args.out / "reading_attribution.svg")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
