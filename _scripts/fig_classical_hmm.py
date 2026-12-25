#!/usr/bin/env python3
"""Figures and numbers for classical/08-hmms.qmd.

Two computed pieces.

1. A two-state HMM small enough to print. States {quiescent, enhancer},
   one binary emission (H3K27ac present or absent), parameters chosen by hand
   and labeled in the text as a teaching example. The forward algorithm and
   Viterbi are both run over the same six-bin observation sequence, every
   trellis cell is recorded, and the page prints them.

2. A real multivariate-Bernoulli HMM, trained by Baum-Welch on binarized
   ENCODE HCT116 peak calls for five marks over chr8 in 200 bp bins. This is
   the same shape of model ChromHMM fits. The emission probabilities it learns
   are reported as numbers, together with how much of chr8 each state covers,
   so the page can show that the states come out of the data and the *names*
   do not.

Outputs
  _generated/classical-hmm-trellis.svg
  _generated/classical-hmm-emissions.svg
  _generated/classical-hmm-values.json

Run: python3 _scripts/fig_classical_hmm.py
"""

from __future__ import annotations

import gzip
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_classical_common import (Fig, color, nice_ticks, series_color,
                                 write_values)

CACHE = Path(os.environ.get("CLASSICAL_CACHE", "/tmp/classical-encode-rna"))

# ENCODE HCT116 peak files, one per mark. Accessions recorded so the page can
# cite them.
MARKS = {
    "H3K4me3": "ENCFF193OXS",
    "H3K27ac": "ENCFF282FCC",
    "H3K4me1": "ENCFF090TSM",
    "H3K27me3": "ENCFF139GNZ",
    "CTCF": "ENCFF072BUT",
}
BIN = 200
CHR8_LEN = 145_138_636          # hg38 chr8
N_STATES = 6
SEED = 2

# --------------------------------------------------------------------------
# 1. the printable two-state model
# --------------------------------------------------------------------------
STATES = ["quiescent", "enhancer"]
START = np.array([0.8, 0.2])
TRANS = np.array([[0.90, 0.10],
                  [0.30, 0.70]])
# P(mark present | state)
EMIT = np.array([[0.05, 0.95],       # quiescent: absent 0.95
                 [0.80, 0.20]])      # enhancer:  present 0.80
OBS = [1, 1, 0, 1, 1, 0]             # 1 = H3K27ac peak in the bin


def forward(obs):
    T, K = len(obs), len(STATES)
    alpha = np.zeros((T, K))
    scale = np.zeros(T)
    cells = []
    for t in range(T):
        for k in range(K):
            e = EMIT[k, 0] if obs[t] else EMIT[k, 1]
            if t == 0:
                alpha[t, k] = START[k] * e
            else:
                alpha[t, k] = (alpha[t - 1] @ TRANS[:, k]) * e
        scale[t] = alpha[t].sum()
        cells.append({"bin": t + 1, "observation": obs[t],
                      "alpha": [round(float(v), 8) for v in alpha[t]],
                      "running_total": round(float(scale[t]), 8)})
    return alpha, cells, float(alpha[-1].sum())


def viterbi(obs):
    T, K = len(obs), len(STATES)
    delta = np.zeros((T, K))
    psi = np.zeros((T, K), dtype=int)
    cells = []
    for t in range(T):
        for k in range(K):
            e = EMIT[k, 0] if obs[t] else EMIT[k, 1]
            if t == 0:
                delta[t, k] = START[k] * e
            else:
                cand = delta[t - 1] * TRANS[:, k]
                psi[t, k] = int(np.argmax(cand))
                delta[t, k] = cand.max() * e
        cells.append({"bin": t + 1, "observation": obs[t],
                      "delta": [round(float(v), 8) for v in delta[t]],
                      "backpointer": [STATES[j] for j in psi[t]] if t else None})
    path = [int(np.argmax(delta[-1]))]
    for t in range(T - 1, 0, -1):
        path.append(int(psi[t, path[-1]]))
    path.reverse()
    return delta, cells, [STATES[k] for k in path], float(delta[-1].max())


# --------------------------------------------------------------------------
# 2. the real ChromHMM-shaped model
# --------------------------------------------------------------------------
def binarize() -> np.ndarray:
    """A bins x marks 0/1 matrix for chr8 from real ENCODE peak calls."""
    npy = CACHE / f"chr8_marks_{BIN}bp.npy"
    if npy.exists():
        return np.load(npy)
    nbins = CHR8_LEN // BIN
    M = np.zeros((nbins, len(MARKS)), dtype=np.int8)
    CACHE.mkdir(parents=True, exist_ok=True)
    for j, (mark, acc) in enumerate(MARKS.items()):
        p = CACHE / f"{acc}.bed.gz"
        if not p.exists():
            print(f"downloading {mark} {acc}")
            urllib.request.urlretrieve(
                f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz", p)
        with gzip.open(p, "rt") as fh:
            for line in fh:
                f = line.split("\t")
                if f[0] != "chr8":
                    continue
                a, b = int(f[1]) // BIN, min(int(f[2]) // BIN + 1, nbins)
                M[a:b, j] = 1
    np.save(npy, M)
    return M


def baum_welch(O, K, iters=25, seed=SEED):
    """Multivariate-Bernoulli HMM, scaled forward-backward. O is bins x marks."""
    rng = np.random.default_rng(seed)
    T, D = O.shape
    E = rng.uniform(0.1, 0.9, (K, D))
    A = rng.uniform(0.8, 1.2, (K, K)) + np.eye(K) * K
    A /= A.sum(axis=1, keepdims=True)
    pi = np.full(K, 1.0 / K)
    lls = []
    for _ in range(iters):
        # emission likelihood per bin per state
        logB = O @ np.log(E).T + (1 - O) @ np.log(1 - E).T
        B = np.exp(logB - logB.max(axis=1, keepdims=True))
        off = logB.max(axis=1)
        alpha = np.zeros((T, K))
        c = np.zeros(T)
        alpha[0] = pi * B[0]
        c[0] = alpha[0].sum()
        alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            c[t] = alpha[t].sum()
            alpha[t] /= c[t]
        beta = np.zeros((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        g = alpha * beta
        g /= g.sum(axis=1, keepdims=True)
        xi = np.zeros((K, K))
        for t in range(T - 1):
            m = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * A / c[t + 1]
            xi += m
        A = xi / xi.sum(axis=1, keepdims=True)
        pi = g[0] / g[0].sum()
        E = (g.T @ O) / g.sum(axis=0)[:, None]
        E = np.clip(E, 1e-4, 1 - 1e-4)
        lls.append(float(np.log(c).sum() + off.sum()))
    path = g.argmax(axis=1)
    return E, A, pi, lls, path, g


def main():
    alpha, fcells, ftotal = forward(OBS)
    delta, vcells, vpath, vprob = viterbi(OBS)

    # the same sequence, with every path enumerated, so the page can say that
    # the forward total is the sum over all 2^6 paths
    import itertools
    total_check = 0.0
    for comb in itertools.product([0, 1], repeat=len(OBS)):
        p = START[comb[0]]
        p *= EMIT[comb[0], 0 if OBS[0] else 1]
        for t in range(1, len(OBS)):
            p *= TRANS[comb[t - 1], comb[t]]
            p *= EMIT[comb[t], 0 if OBS[t] else 1]
        total_check += p

    O = binarize()
    covered = O.any(axis=1)
    sub = O[covered | (np.arange(len(O)) % 7 == 0)]    # keep it tractable
    E, A, pi, lls, path, g = baum_welch(sub.astype(float), N_STATES)
    occ = np.bincount(path, minlength=N_STATES) / len(path)
    order = np.argsort(-occ)

    write_values("classical-hmm-values.json", {
        "teaching_model": {
            "states": STATES,
            "start": [float(v) for v in START],
            "transitions": [[float(v) for v in row] for row in TRANS],
            "emission_present": {STATES[k]: float(EMIT[k, 0]) for k in range(2)},
            "observations": OBS,
            "observation_meaning": "1 = an H3K27ac peak overlaps the bin",
            "forward_cells": fcells,
            "forward_total_probability": round(ftotal, 10),
            "forward_total_by_enumerating_all_paths": round(total_check, 10),
            "n_paths_enumerated": 2 ** len(OBS),
            "viterbi_cells": vcells,
            "viterbi_path": vpath,
            "viterbi_path_probability": round(vprob, 10),
            "viterbi_share_of_total": round(vprob / ftotal, 6),
        },
        "real_model": {
            "marks": {m: a for m, a in MARKS.items()},
            "source": "ENCODE HCT116 peak calls, chr8 only",
            "bin_size_bp": BIN,
            "bins_on_chr8": int(len(O)),
            "bins_with_any_mark": int(covered.sum()),
            "bins_used_for_training": int(len(sub)),
            "n_states": N_STATES,
            "baum_welch_iterations": len(lls),
            "log_likelihood_first": round(lls[0], 1),
            "log_likelihood_last": round(lls[-1], 1),
            "emission_probabilities": {
                f"state {i + 1}": {m: round(float(E[s, j]), 3)
                                   for j, m in enumerate(MARKS)}
                for i, s in enumerate(order)},
            "state_occupancy": {f"state {i + 1}": round(float(occ[s]), 4)
                                for i, s in enumerate(order)},
            "self_transition_probability": {
                f"state {i + 1}": round(float(A[s, s]), 3)
                for i, s in enumerate(order)},
            "note": ("the model produced states and emission probabilities; "
                     "every biological name for them is added by a person "
                     "afterwards"),
        },
    })

    # ---- figure: the trellis ---------------------------------------------
    f = Fig(680, 360, pad=(96, 110, 66, 30))
    T = len(OBS)
    f.xlim(-0.4, T - 0.6).ylim(-0.6, 1.6)
    f.axes(xticks=[], yticks=[], grid=False)
    best = {s: None for s in range(2)}
    for t in range(T):
        for k in range(2):
            x, y = t, 1 - k
            on_path = vpath[t] == STATES[k]
            f.point(x, y, shape="circle",
                    fill=color("ok-vermillion") if on_path else color("ok-blue"),
                    r=16 if on_path else 13, opacity=0.9)
            f.text(x, y, f"{alpha[t, k]:.2e}".replace("e-0", "e-"), dy=4,
                   size=8.2, fill="var(--bg, #ffffff)")
            if t:
                for j in range(2):
                    f.line(t - 1, 1 - j, x, y, width=0.9, opacity=0.35)
    for t in range(T):
        f.text(t, -0.45, f"bin {t + 1}", size=10.5)
        f.text(t, -0.62, "peak" if OBS[t] else "none", size=10, opacity=0.8)
    for k in range(2):
        f.text(f.pl - 10, f.sy(1 - k) + 4, STATES[k], anchor="end", size=11.5,
               px=True)
    f.text(f.w - 104, f.pt + 24, "forward total", anchor="start", size=11, px=True)
    f.text(f.w - 104, f.pt + 40, f"{ftotal:.3e}", anchor="start", size=12,
           px=True, weight="600")
    f.text(f.w - 104, f.pt + 66, "best single path", anchor="start", size=11, px=True)
    f.text(f.w - 104, f.pt + 82, f"{vprob:.3e}", anchor="start", size=12,
           px=True, weight="600")
    f.text(f.w - 104, f.pt + 104,
           f"{vprob / ftotal * 100:.0f}% of the total", anchor="start",
           size=10.5, px=True, opacity=0.85)
    f.save("classical-hmm-trellis.svg",
           f"Forward trellis of a two-state teaching HMM over six bins, with "
           f"the alpha value printed in each cell and the Viterbi path "
           f"highlighted. The forward algorithm totals {ftotal:.3e} over all "
           f"{2 ** T} paths; the single best path carries {vprob:.3e}, which is "
           f"{vprob / ftotal * 100:.0f} percent of it.")

    # ---- figure: learned emissions ---------------------------------------
    f = Fig(640, 360, pad=(78, 120, 64, 30))
    marks = list(MARKS)
    f.xlim(-0.6, len(marks) - 0.4).ylim(-0.6, N_STATES - 0.4)
    f.axes(xticks=[], yticks=[], grid=False)
    for i, s in enumerate(order):
        yy = N_STATES - 1 - i
        for j, m in enumerate(marks):
            v = float(E[s, j])
            f.rect(j - 0.45, yy - 0.42, 0.9, 0.84,
                   fill=color("ok-blue"), opacity=max(0.06, v))
            f.text(j, yy, f"{v:.2f}", dy=4, size=10)
        f.text(f.pl - 8, f.sy(yy) + 4, f"state {i + 1}", anchor="end",
               size=11, px=True)
        f.text(f.w - 114, f.sy(yy) + 4,
               f"{occ[s] * 100:.1f}% of bins", anchor="start", size=10.5, px=True)
    for j, m in enumerate(marks):
        f.raw(f'<text x="{f.sx(j):.2f}" y="{f.sy(-0.55):.2f}" '
              f'text-anchor="end" font-size="10.5" fill="currentColor" '
              f'transform="rotate(-35 {f.sx(j):.2f} {f.sy(-0.55):.2f})">{m}</text>')
    f.save("classical-hmm-emissions.svg",
           f"Emission probabilities of a {N_STATES}-state multivariate-Bernoulli "
           f"HMM trained by Baum-Welch on binarized ENCODE HCT116 peak calls "
           f"for five marks across chr8, with the share of bins each state "
           f"takes. Each cell is the probability that the mark is present in a "
           f"bin assigned to that state; the states are numbered, not named.")


if __name__ == "__main__":
    main()
