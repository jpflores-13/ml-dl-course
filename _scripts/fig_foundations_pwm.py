#!/usr/bin/env python3
"""Numbers and figures for foundations/04-pwm.qmd (and 03-logistic-regression.qmd).

Two matrices:

1. A six-base teaching example built from eight invented aligned sites. The
   sites are invented; they are labeled as a teaching example in the page.
2. The real CTCF matrix JASPAR MA0139.1, fetched from the JASPAR API and
   cached under _generated/ so a later render does not need the network.

Outputs (all under _generated/):
  foundations_pwm_numbers.json      every number the page quotes
  foundations_pwm_tables.md         PFM / PPM / PWM tables for the teaching example
  foundations_pwm_scan.md           the both-strand scan table
  foundations_logo_teaching.svg     sequence logo of the teaching matrix
  foundations_logo_ma0139.svg       sequence logo of MA0139.1
  ma0139.1.json                     the cached JASPAR record

Run:  python3 _scripts/fig_foundations_pwm.py
"""
import json
import math
import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASES = "ACGT"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "_generated")
os.makedirs(OUT, exist_ok=True)

# Ink follows the page theme; see fig_foundations_common.save_svg.
from fig_foundations_common import OK, SENTINEL, save_svg  # noqa: E402

LETTER_COLORS = {"A": OK["green"], "C": OK["blue"], "G": OK["orange"], "T": OK["vermillion"]}

# ---------------------------------------------------------------- teaching set
# Eight invented aligned sites around a TGACGT core. Position 1 carries all four
# bases, so the reader sees a nearly uninformative column next to informative ones.
TEACH_SITES = [
    "TGACGT",
    "TGACGT",
    "AGACGT",
    "CGACGT",
    "GGACGT",
    "TAACGT",
    "TGAAGT",
    "TGACGA",
]
TEACH_TARGET = "GGTGACGTCAGG"   # the 12-bp stretch the page scans
PSEUDOCOUNT = 0.25              # one pseudo-site spread over the four bases
BACKGROUND = 0.25               # uniform background, stated in the page


def pfm_from_sites(sites):
    width = len(sites[0])
    counts = np.zeros((4, width))
    for site in sites:
        for j, base in enumerate(site):
            counts[BASES.index(base), j] += 1
    return counts


def ppm_from_pfm(counts, pseudocount=PSEUDOCOUNT):
    n = counts.sum(axis=0)
    return (counts + pseudocount) / (n + 4 * pseudocount)


def pwm_from_ppm(ppm, background=BACKGROUND):
    return np.log2(ppm / background)


def information_content(ppm):
    """Bits per column: 2 - H, with H the Shannon entropy of the column."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(ppm > 0, ppm * np.log2(ppm), 0.0)
    return 2.0 + terms.sum(axis=0)


def score(pwm, seq):
    return float(sum(pwm[BASES.index(b), j] for j, b in enumerate(seq)))


def revcomp(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def scan(pwm, seq):
    """Score every window on both strands. Positions are 1-based starts on the
    given (plus) strand."""
    width = pwm.shape[1]
    rows = []
    for i in range(len(seq) - width + 1):
        window = seq[i:i + width]
        rows.append(
            {
                "start": i + 1,
                "plus_window": window,
                "plus": round(score(pwm, window), 2),
                "minus_window": revcomp(window),
                "minus": round(score(pwm, revcomp(window)), 2),
            }
        )
    return rows


# ------------------------------------------------------------------- JASPAR
def jaspar_matrix(matrix_id="MA0139.1"):
    cache = os.path.join(OUT, f"{matrix_id}.json")
    if not os.path.exists(cache):
        url = f"https://jaspar.elixir.no/api/v1/matrix/{matrix_id}/?format=json"
        with urllib.request.urlopen(url, timeout=60) as handle:
            payload = json.load(handle)
        with open(cache, "w") as handle:
            json.dump(payload, handle, indent=1)
    with open(cache) as handle:
        return json.load(handle)


# ------------------------------------------------------------------- figures
def draw_logo(ppm, name, title):
    import matplotlib.pyplot as plt
    import logomaker
    import pandas as pd

    ic = information_content(ppm)
    heights = pd.DataFrame(
        (ppm * ic).T, columns=list(BASES), index=range(1, ppm.shape[1] + 1)
    )
    width = max(3.2, 0.42 * ppm.shape[1] + 1.2)
    fig, ax = plt.subplots(figsize=(width, 2.4))
    logo = logomaker.Logo(heights, ax=ax, color_scheme=LETTER_COLORS, show_spines=False)
    logo.style_xticks(anchor=1, spacing=1)
    ax.set_ylabel("bits")
    ax.set_xlabel("position")
    ax.set_ylim(0, 2)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(SENTINEL)
    ax.set_title(title, loc="left")
    return save_svg(fig, name)


def md_table(matrix, width, fmt="{:.0f}", label="base"):
    header = "| " + label + " | " + " | ".join(str(j + 1) for j in range(width)) + " |"
    rule = "|" + "---|" * (width + 1)
    rows = [
        "| " + b + " | " + " | ".join(fmt.format(matrix[i, j]) for j in range(width)) + " |"
        for i, b in enumerate(BASES)
    ]
    return "\n".join([header, rule] + rows)


def main():
    out = {}

    # ---- teaching example
    counts = pfm_from_sites(TEACH_SITES)
    ppm = ppm_from_pfm(counts)
    pwm = pwm_from_ppm(ppm)
    ic = information_content(ppm)
    consensus = "".join(BASES[i] for i in counts.argmax(axis=0))

    rows = scan(pwm, TEACH_TARGET)
    best = max(rows, key=lambda r: max(r["plus"], r["minus"]))
    best_strand = "+" if best["plus"] >= best["minus"] else "-"

    out["teaching"] = {
        "sites": TEACH_SITES,
        "n_sites": len(TEACH_SITES),
        "width": counts.shape[1],
        "pseudocount": PSEUDOCOUNT,
        "background": BACKGROUND,
        "consensus": consensus,
        "ic_per_position": [round(float(v), 2) for v in ic],
        "ic_total": round(float(ic.sum()), 2),
        "score_consensus": round(score(pwm, consensus), 2),
        "score_max_possible": round(float(pwm.max(axis=0).sum()), 2),
        "score_min_possible": round(float(pwm.min(axis=0).sum()), 2),
        "target": TEACH_TARGET,
        "best_start": best["start"],
        "best_strand": best_strand,
        "best_score": max(best["plus"], best["minus"]),
        "n_windows": len(rows),
        "pfm": counts.tolist(),
        "ppm": np.round(ppm, 3).tolist(),
        "pwm": np.round(pwm, 2).tolist(),
    }

    with open(os.path.join(OUT, "foundations_pwm_tables.md"), "w") as handle:
        handle.write("**PFM (counts)**\n\n" + md_table(counts, 6) + "\n\n")
        handle.write("**PPM (probabilities, pseudocount 0.25)**\n\n"
                     + md_table(ppm, 6, "{:.3f}") + "\n\n")
        handle.write("**PWM (log2 odds vs. a uniform background, bits)**\n\n"
                     + md_table(pwm, 6, "{:+.2f}") + "\n")

    with open(os.path.join(OUT, "foundations_pwm_scan.md"), "w") as handle:
        handle.write("| start | plus-strand window | score | minus-strand window | score |\n")
        handle.write("|---|---|---|---|---|\n")
        for r in rows:
            handle.write(
                f"| {r['start']} | `{r['plus_window']}` | {r['plus']:+.2f} "
                f"| `{r['minus_window']}` | {r['minus']:+.2f} |\n"
            )

    # ---- real CTCF matrix
    record = jaspar_matrix("MA0139.1")
    ctcf_counts = np.array([record["pfm"][b] for b in BASES], dtype=float)
    # Same pseudocount convention as the teaching example, so the two logos
    # are built the same way.
    ctcf_ppm = ppm_from_pfm(ctcf_counts)
    ctcf_ic = information_content(ctcf_ppm)
    per_column = ctcf_counts.sum(axis=0)
    out["ma0139_1"] = {
        "matrix_id": record["matrix_id"],
        "name": record["name"],
        "collection": record["collection"],
        "species": [s.get("name") for s in record.get("species", [])],
        "class": record.get("class"),
        "family": record.get("family"),
        "width": int(ctcf_counts.shape[1]),
        "counts_per_column_min": float(per_column.min()),
        "counts_per_column_max": float(per_column.max()),
        "counts_per_column_mean": round(float(per_column.mean()), 1),
        "consensus": "".join(BASES[i] for i in ctcf_counts.argmax(axis=0)),
        "ic_per_position": [round(float(v), 2) for v in ctcf_ic],
        "ic_total": round(float(ctcf_ic.sum()), 2),
        "most_informative_position": int(ctcf_ic.argmax()) + 1,
        "most_informative_bits": round(float(ctcf_ic.max()), 2),
        "least_informative_position": int(ctcf_ic.argmin()) + 1,
        "least_informative_bits": round(float(ctcf_ic.min()), 2),
    }

    draw_logo(ppm, "foundations_logo_teaching",
              "Teaching example, eight invented sites")
    draw_logo(ctcf_ppm, "foundations_logo_ma0139", "CTCF, JASPAR MA0139.1")

    with open(os.path.join(OUT, "foundations_pwm_numbers.json"), "w") as handle:
        json.dump(out, handle, indent=1)

    t = out["teaching"]
    print(f"teaching: consensus {t['consensus']}, total IC {t['ic_total']} bits, "
          f"consensus score {t['score_consensus']:+.2f} bits, "
          f"best hit start {t['best_start']} strand {t['best_strand']} "
          f"score {t['best_score']:+.2f}")
    c = out["ma0139_1"]
    print(f"MA0139.1: {c['width']} bp, {c['counts_per_column_mean']} counts/column, "
          f"consensus {c['consensus']}, total IC {c['ic_total']} bits")


if __name__ == "__main__":
    main()
