#!/usr/bin/env python3
"""Figures and numbers for classical/07-mixtures-em.qmd.

The data are real. For every 200 bp window in the chr8 CTCF dataset (see
fig_classical_seqdata.py) the number of occurrences of the CTCF core 6-mer
GCCACC (and its reverse complement GGTGGC) is counted. Half the windows are
peak summits and half are GC-matched background, so the collection really is a
two-component mixture, and we know the answer: the true mixing proportion is
0.5 and the true labels are on file.

Three computed pieces.

1. Ten real values, two starting guesses, and the E step and M step written out
   in full for two iterations, so the page can print the arithmetic.
2. The same EM run to convergence on all windows, with the fitted means,
   standard deviations and mixing proportion compared against the labels.
3. The same data under k-means (hard assignment), for the contrast.

Outputs
  _generated/classical-em-steps.svg
  _generated/classical-em-fit.svg
  _generated/classical-em-values.json

Run: python3 _scripts/fig_classical_em.py
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_classical_common import (Fig, color, nice_ticks, series_color,
                                 write_values)
import fig_classical_seqdata as seqdata

CORE = "GCCACC"      # inside the JASPAR MA0139.1 consensus TGGCCACCAGGGGGCGCTA
COMP = str.maketrans("ACGT", "TGCA")


def core_counts(seqs):
    rc = CORE.translate(COMP)[::-1]
    out = np.zeros(len(seqs))
    for i, s in enumerate(seqs):
        out[i] = s.count(CORE) + s.count(rc)
    return out


def norm_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def em_gmm(x, mu, sd, pi, iters=200, tol=1e-9, record=0):
    """Two-component 1-D Gaussian mixture. Returns params, log-likelihood
    trace, and a record of the first `record` iterations."""
    mu = list(map(float, mu))
    sd = list(map(float, sd))
    pi = list(map(float, pi))
    trace, steps = [], []
    for it in range(iters):
        a = pi[0] * norm_pdf(x, mu[0], sd[0])
        b = pi[1] * norm_pdf(x, mu[1], sd[1])
        tot = a + b
        r = a / tot                                  # responsibility for comp 1
        ll = float(np.log(tot).sum())
        trace.append(ll)
        if it < record:
            steps.append({
                "iteration": it + 1,
                "params_before": {"mu": [round(v, 4) for v in mu],
                                  "sd": [round(v, 4) for v in sd],
                                  "pi": [round(v, 4) for v in pi]},
                "E_step_responsibilities": [round(float(v), 4) for v in r],
                "log_likelihood": round(ll, 4),
            })
        n1 = float(r.sum())
        n2 = float(len(x) - n1)
        new_mu = [float((r * x).sum() / n1), float(((1 - r) * x).sum() / n2)]
        new_sd = [float(np.sqrt((r * (x - new_mu[0]) ** 2).sum() / n1)),
                  float(np.sqrt(((1 - r) * (x - new_mu[1]) ** 2).sum() / n2))]
        new_pi = [n1 / len(x), n2 / len(x)]
        if it < record:
            steps[-1]["M_step"] = {
                "effective_n": [round(n1, 4), round(n2, 4)],
                "mu": [round(v, 4) for v in new_mu],
                "sd": [round(v, 4) for v in new_sd],
                "pi": [round(v, 4) for v in new_pi]}
        done = (abs(new_mu[0] - mu[0]) < tol and abs(new_mu[1] - mu[1]) < tol)
        mu, sd, pi = new_mu, new_sd, new_pi
        if done:
            break
    return {"mu": mu, "sd": sd, "pi": pi, "iterations": it + 1}, trace, steps


def main():
    d = seqdata.build()
    x = core_counts(d["seqs"])
    y = d["y"]

    truth = {
        "core_kmer": CORE,
        "revcomp": CORE.translate(COMP)[::-1],
        "windows": int(len(x)),
        "true_mixing_proportion": round(float(y.mean()), 4),
        "mean_in_peaks": round(float(x[y == 1].mean()), 4),
        "mean_in_background": round(float(x[y == 0].mean()), 4),
        "sd_in_peaks": round(float(x[y == 1].std(ddof=1)), 4),
        "sd_in_background": round(float(x[y == 0].std(ddof=1)), 4),
        "max_count": int(x.max()),
    }

    # ---- 1. ten real values, two iterations written out ------------------
    rng = np.random.default_rng(4)
    pick = np.concatenate([rng.choice(np.where(y == 1)[0], 5, replace=False),
                           rng.choice(np.where(y == 0)[0], 5, replace=False)])
    xs = x[pick]
    start_mu = [float(xs.max()), float(xs.min())]
    start_sd = [1.0, 1.0]
    _, _, steps = em_gmm(xs, start_mu, start_sd, [0.5, 0.5], iters=2, record=2)
    hand = {
        "window_centers": [int(c) for c in d["centers"][pick]],
        "true_labels": [int(v) for v in y[pick]],
        "values": [float(v) for v in xs],
        "start": {"mu": start_mu, "sd": start_sd, "pi": [0.5, 0.5]},
        "steps": steps,
    }

    # ---- 2. the full fit -------------------------------------------------
    fit, trace, _ = em_gmm(x, [float(x.max()), 0.0], [1.0, 1.0], [0.5, 0.5])
    a = fit["pi"][0] * norm_pdf(x, fit["mu"][0], fit["sd"][0])
    b = fit["pi"][1] * norm_pdf(x, fit["mu"][1], fit["sd"][1])
    r = a / (a + b)
    hard = (r > 0.5).astype(int)
    agree = float(max((hard == y).mean(), (hard != y).mean()))
    soft_mid = float(((r > 0.1) & (r < 0.9)).mean())

    # ---- 3. k-means on the same numbers ----------------------------------
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(x.reshape(-1, 1))
    kl = km.labels_
    km_agree = float(max((kl == y).mean(), (kl != y).mean()))

    write_values("classical-em-values.json", {
        "real_data": {
            "source": "ENCODE HCT116 CTCF IDR peaks ENCFF072BUT, chr8 only",
            "feature": f"occurrences of {CORE} or its reverse complement in a "
                       f"200 bp window",
            **truth},
        "by_hand": hand,
        "full_fit": {
            "mu": [round(v, 4) for v in fit["mu"]],
            "sd": [round(v, 4) for v in fit["sd"]],
            "pi": [round(v, 4) for v in fit["pi"]],
            "iterations_to_converge": fit["iterations"],
            "final_log_likelihood": round(trace[-1], 2),
            "log_likelihood_first_five": [round(v, 2) for v in trace[:5]],
            "agreement_with_peak_labels": round(agree, 4),
            "fraction_with_responsibility_between_0.1_and_0.9":
                round(soft_mid, 4),
        },
        "kmeans_on_same_values": {
            "centers": sorted(round(float(v), 4) for v in km.cluster_centers_.ravel()),
            "agreement_with_peak_labels": round(km_agree, 4),
            "note": "k-means gives every window a 0 or 1, with no middle",
        },
    })

    # ---- figure: the E step, drawn ---------------------------------------
    f = Fig(680, 330, pad=(60, 24, 70, 26))
    order = np.argsort(xs)
    f.xlim(-0.6, len(xs) - 0.4).ylim(0, 1.05)
    f.axes(xticks=[], yticks=[0, 0.25, 0.5, 0.75, 1.0],
           ylabel="responsibility of component 1", yfmt=lambda v: f"{v:.2f}")
    r1 = steps[0]["E_step_responsibilities"]
    r2 = steps[1]["E_step_responsibilities"]
    for j, i in enumerate(order):
        f.rect(j - 0.38, 0, 0.36, r1[i], fill=series_color(0), opacity=0.9)
        f.rect(j + 0.02, 0, 0.36, r2[i], fill=series_color(1), opacity=0.9)
        f.raw(f'<text x="{f.sx(j):.2f}" y="{f.sy(0) + 14:.2f}" '
              f'text-anchor="middle" font-size="10.5" fill="currentColor" '
              f'font-family="ui-monospace, monospace">{int(xs[i])}</text>')
        f.raw(f'<text x="{f.sx(j):.2f}" y="{f.sy(0) + 28:.2f}" '
              f'text-anchor="middle" font-size="10" fill="currentColor" '
              f'opacity="0.75">{"peak" if y[pick][i] else "bg"}</text>')
    f.line(-0.6, 0.5, len(xs) - 0.4, 0.5, dash="4 3", width=1.1)
    f.text(f.w / 2, f.h - 6, f"count of {CORE} in the window, and its true label",
           size=11.5, px=True)
    f.legend([("after E step 1", series_color(0), None),
              ("after E step 2", series_color(1), None)],
             x=f.pl + 16, y=f.pt + 18)
    f.save("classical-em-steps.svg",
           f"Responsibilities assigned to component 1 for ten real chr8 "
           f"windows after the first and second E step, with each window's "
           f"{CORE} count and its true label underneath. Windows with no copy "
           f"of the core move toward component 2 and windows with two or more "
           f"move toward component 1, and the middle of the range stays "
           f"undecided.")

    # ---- figure: the fitted mixture over the real histogram --------------
    f = Fig(660, 370, pad=(66, 24, 52, 24))
    bins = np.arange(-0.5, min(truth["max_count"], 9) + 1.5)
    h, edges = np.histogram(x, bins=bins, density=True)
    f.xlim(-0.8, bins[-1] + 0.3).ylim(0, h.max() * 1.18)
    f.axes(xticks=list(range(0, int(bins[-1]) + 1)),
           yticks=nice_ticks(0, h.max() * 1.18, 5),
           xlabel=f"copies of {CORE} in a 200 bp window",
           ylabel="density", yfmt=lambda v: f"{v:.2f}")
    for i in range(len(h)):
        f.rect(edges[i] + 0.06, 0, 0.88, h[i], fill="currentColor", opacity=0.18)
    grid = np.linspace(-0.8, bins[-1] + 0.3, 400)
    for c in (0, 1):
        f.path(list(zip(grid, fit["pi"][c] * norm_pdf(grid, fit["mu"][c],
                                                      fit["sd"][c]))),
               stroke=series_color(c), width=2.2)
    f.path(list(zip(grid, sum(fit["pi"][c] * norm_pdf(grid, fit["mu"][c],
                                                      fit["sd"][c])
                              for c in (0, 1)))),
           stroke="currentColor", width=1.6, dash="5 3")
    f.legend([(f"component 1: mean {fit['mu'][0]:.2f}, sd {fit['sd'][0]:.2f}, "
               f"weight {fit['pi'][0]:.2f}", series_color(0), None),
              (f"component 2: mean {fit['mu'][1]:.2f}, sd {fit['sd'][1]:.2f}, "
               f"weight {fit['pi'][1]:.2f}", series_color(1), None),
              ("their sum", "currentColor", None)],
             x=f.pl + 20, y=f.pt + 20)
    f.save("classical-em-fit.svg",
           f"A two-component Gaussian mixture fitted by EM to the number of "
           f"{CORE} copies in {len(x):,} real chr8 windows, drawn over the "
           f"observed histogram. EM converged in {fit['iterations']} "
           f"iterations to weights {fit['pi'][0]:.2f} and {fit['pi'][1]:.2f}, "
           f"against a true peak fraction of "
           f"{truth['true_mixing_proportion']:.2f}.")


if __name__ == "__main__":
    main()
