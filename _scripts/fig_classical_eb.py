#!/usr/bin/env python3
"""Figures and numbers for classical/09-empirical-bayes.qmd.

The data are real: the ENCODE total RNA-seq matrix built by
fig_classical_pca.py (13 files, GENCODE V29, RSEM). The five K562 files are
treated as five replicates of one condition, which is what they are.

1. Shrinkage, drawn. Per-gene sample variances of log2 TPM with n = 5 are
   noisy. limma's hyperparameters (prior degrees of freedom d0 and prior
   variance s0^2) are estimated from the real variances by Smyth's method of
   moments, and the moderated variances are computed. The figure shows the
   before and after.

2. Why n = 3 needs it. The same calculation is repeated with only the first
   three K562 files, and the gene-by-gene rank agreement between the n = 3 and
   the n = 5 estimates is measured, raw and moderated.

3. The DESeq2 side: gene-wise dispersions estimated from the real K562 counts,
   the mean-dispersion trend fitted to them, and the shrunk values.

Outputs
  _generated/classical-eb-shrinkage.svg
  _generated/classical-eb-dispersion.svg
  _generated/classical-eb-values.json

Run: python3 _scripts/fig_classical_eb.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import digamma, polygamma
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_classical_common import (Fig, color, nice_ticks, series_color,
                                 write_values)
import fig_classical_pca as pcamod

K562 = [i for i, (_, cl, _, _) in enumerate(pcamod.SAMPLES) if cl == "K562"]


def fit_fdist(s2, df):
    """Smyth (2004) method of moments: estimate d0 and s0^2 from a set of
    sample variances with df degrees of freedom each."""
    z = np.log(s2)
    e = z - digamma(df / 2) + math.log(df / 2)
    mean_e = float(e.mean())
    var_e = float(e.var(ddof=1)) - float(polygamma(1, df / 2))
    if var_e <= 0:
        return math.inf, float(np.exp(mean_e))

    def g(d0):
        return polygamma(1, d0 / 2) - var_e

    lo, hi = 1e-4, 1e4
    if g(lo) * g(hi) > 0:
        d0 = hi
    else:
        d0 = brentq(g, lo, hi)
    s0sq = float(np.exp(mean_e + digamma(d0 / 2) - math.log(d0 / 2)))
    return float(d0), s0sq


def spearman(a, b):
    def rk(v):
        o = np.argsort(v)
        r = np.empty_like(o, dtype=float)
        r[o] = np.arange(len(v), dtype=float)
        return r
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def main():
    genes, syms, types, counts, tpm = pcamod.build_matrix()
    keep = (tpm[:, K562] >= 1).all(axis=1)
    L = np.log2(tpm[np.ix_(np.where(keep)[0], K562)] + 1)
    kept_sym = [s for s, k in zip(syms, keep) if k]
    n = L.shape[1]
    s2 = L.var(axis=1, ddof=1)
    ok = s2 > 0
    L, s2, kept_sym = L[ok], s2[ok], [s for s, k in zip(kept_sym, ok) if k]

    df = n - 1
    d0, s0sq = fit_fdist(s2, df)
    s2_mod = (d0 * s0sq + df * s2) / (d0 + df)
    weight_prior = d0 / (d0 + df)

    # same thing with three replicates
    L3 = L[:, :3]
    s2_3 = L3.var(axis=1, ddof=1)
    ok3 = s2_3 > 0
    d0_3, s0sq_3 = fit_fdist(s2_3[ok3], 2)
    s2_3_mod = (d0_3 * s0sq_3 + 2 * s2_3) / (d0_3 + 2)

    # Moderation is monotone in the sample variance at fixed df, so it cannot
    # change the ranking of the variances themselves. What it changes is the
    # ranking of the statistic, because the effect size varies per gene.
    eff3 = L3.mean(axis=1)
    t3_raw = eff3 / np.sqrt(np.where(s2_3 > 0, s2_3, np.nan) / 3)
    t3_mod = eff3 / np.sqrt(s2_3_mod / 3)
    agree_raw = spearman(s2_3[ok3], s2[ok3])
    agree_mod = spearman(s2_3_mod[ok3], s2[ok3])

    # a moderated t-statistic against a one-sample null, to show the effect on
    # ranking: how many genes change rank class
    eff = L.mean(axis=1)
    t_raw = eff / np.sqrt(s2 / n)
    t_mod = eff / np.sqrt(s2_mod / n)
    top_raw = set(np.argsort(-t_raw)[:200])
    top_mod = set(np.argsort(-t_mod)[:200])

    # ---- DESeq2 side: dispersions from the real counts -------------------
    C = counts[np.ix_(np.where(keep)[0], K562)]
    C = C[ok]
    sf = np.exp(np.mean(np.log(C + 0.5), axis=0))
    sf = sf / np.exp(np.mean(np.log(sf)))
    N = C / sf
    mu = N.mean(axis=1)
    v = N.var(axis=1, ddof=1)
    good = (mu > 1) & (v > mu)
    disp = (v[good] - mu[good]) / mu[good] ** 2
    mug = mu[good]
    # the trend DESeq2 fits: alpha(mu) = a1/mu + a0, by least squares in 1/mu
    Xd = np.vstack([1.0 / mug, np.ones_like(mug)]).T
    coef, *_ = np.linalg.lstsq(Xd, disp, rcond=None)
    trend = Xd @ coef
    logres = np.log(disp) - np.log(np.clip(trend, 1e-8, None))
    sd_log = float(np.std(logres, ddof=1))
    # shrink each gene's log dispersion toward the trend, weight from the
    # spread of the residuals and the sampling variance of a log dispersion
    samp_var = polygamma(1, (n - 1) / 2)
    w = sd_log ** 2 / (sd_log ** 2 + samp_var)
    disp_shrunk = np.exp(np.log(np.clip(trend, 1e-8, None)) + w * logres)

    write_values("classical-eb-values.json", {
        "data": {
            "source": "ENCODE total RNA-seq, five K562 files",
            "files": [pcamod.SAMPLES[i][0] for i in K562],
            "experiments": sorted({pcamod.SAMPLES[i][2] for i in K562}),
            "replicates": n,
            "genes_used": int(len(s2)),
            "filter": "TPM >= 1 in all five files, non-zero sample variance",
        },
        "limma_style": {
            "residual_degrees_of_freedom": df,
            "prior_degrees_of_freedom_d0": round(d0, 3),
            "prior_variance_s0_squared": round(s0sq, 5),
            "prior_weight_d0_over_d0_plus_df": round(weight_prior, 4),
            "equivalent_extra_replicates": round(d0, 2),
            "raw_variance_min": round(float(s2.min()), 6),
            "raw_variance_median": round(float(np.median(s2)), 5),
            "raw_variance_max": round(float(s2.max()), 4),
            "moderated_variance_min": round(float(s2_mod.min()), 5),
            "moderated_variance_median": round(float(np.median(s2_mod)), 5),
            "moderated_variance_max": round(float(s2_mod.max()), 4),
            "range_ratio_before": round(float(s2.max() / s2.min()), 1),
            "range_ratio_after": round(float(s2_mod.max() / s2_mod.min()), 1),
            "genes_whose_variance_rose": int((s2_mod > s2).sum()),
            "genes_whose_variance_fell": int((s2_mod < s2).sum()),
            "top200_overlap_raw_vs_moderated_t": len(top_raw & top_mod),
        },
        "three_replicates": {
            "prior_degrees_of_freedom_d0": round(d0_3, 3),
            "prior_variance_s0_squared": round(s0sq_3, 5),
            "spearman_of_variance_with_five_replicate_estimate": round(agree_raw, 4),
            "note_on_variance_ranking": (
                "moderation is monotone in the sample variance at fixed df, so "
                f"the variance ranking is identical ({agree_mod:.4f}); what it "
                "changes is which genes come top on the statistic"),
            "top200_from_three_replicates_also_top200_at_five_raw_t":
                len(set(np.argsort(-np.nan_to_num(t3_raw, nan=-1e9))[:200])
                    & set(np.argsort(-t_mod)[:200])),
            "top200_from_three_replicates_also_top200_at_five_moderated_t":
                len(set(np.argsort(-t3_mod)[:200]) & set(np.argsort(-t_mod)[:200])),
            "genes_compared": int(ok3.sum()),
        },
        "deseq2_style": {
            "genes_with_estimable_dispersion": int(good.sum()),
            "trend_a1_over_mu": round(float(coef[0]), 4),
            "trend_asymptotic_a0": round(float(coef[1]), 5),
            "sd_of_log_residuals": round(sd_log, 4),
            "shrinkage_weight_on_the_gene": round(float(w), 4),
            "dispersion_median_before": round(float(np.median(disp)), 5),
            "dispersion_median_after": round(float(np.median(disp_shrunk)), 5),
            "dispersion_iqr_before": round(
                float(np.subtract(*np.percentile(disp, [75, 25]))), 5),
            "dispersion_iqr_after": round(
                float(np.subtract(*np.percentile(disp_shrunk, [75, 25]))), 5),
        },
    })

    # ---- figure: raw against moderated variance ---------------------------
    rng = np.random.default_rng(1)
    idx = rng.choice(len(s2), min(2500, len(s2)), replace=False)
    f = Fig(640, 400, pad=(70, 24, 54, 24))
    lo = math.log10(max(s2.min(), 1e-6))
    hi = math.log10(s2.max())
    f.xlim(lo - 0.15, hi + 0.15).ylim(lo - 0.15, hi + 0.15)
    ticks = [t for t in (-6, -5, -4, -3, -2, -1, 0, 1) if lo - 0.2 < t < hi + 0.2]
    f.axes(xticks=ticks, yticks=ticks,
           xlabel="per-gene sample variance of log2 TPM, n = 5",
           ylabel="moderated variance",
           xfmt=lambda v: f"1e{v:.0f}", yfmt=lambda v: f"1e{v:.0f}")
    f.path([(lo - 0.15, lo - 0.15), (hi + 0.15, hi + 0.15)],
           stroke="currentColor", width=1.1, dash="4 3")
    for i in idx:
        f.point(math.log10(s2[i]), math.log10(s2_mod[i]), r=1.7,
                fill=series_color(0), opacity=0.5)
    f.line(lo - 0.15, math.log10(s0sq), hi + 0.15, math.log10(s0sq),
           stroke=color("ok-vermillion"), width=1.6)
    f.text(hi + 0.1, math.log10(s0sq), f"prior variance s0\u00b2 = {s0sq:.4f}",
           anchor="end", dy=-7, size=11, fill=color("ok-vermillion"))
    f.text(f.pl + 14, f.pt + 22,
           f"d0 = {d0:.2f} prior degrees of freedom, against {df} residual",
           anchor="start", size=11.5, px=True)
    f.text(f.pl + 14, f.pt + 40,
           f"spread falls from {s2.max() / s2.min():,.0f}-fold to "
           f"{s2_mod.max() / s2_mod.min():,.0f}-fold",
           anchor="start", size=11.5, px=True)
    f.save("classical-eb-shrinkage.svg",
           f"Per-gene variance of log2 TPM across five real K562 RNA-seq files, "
           f"raw on the horizontal axis and after empirical-Bayes moderation on "
           f"the vertical, both on log scales. Points are pulled off the "
           f"diagonal toward the fitted prior variance {s0sq:.4f}; the "
           f"gene-to-gene spread drops from {s2.max() / s2.min():,.0f}-fold to "
           f"{s2_mod.max() / s2_mod.min():,.0f}-fold.")

    # ---- figure: dispersion against mean ----------------------------------
    f = Fig(660, 400, pad=(70, 24, 54, 24))
    idx = rng.choice(int(good.sum()), min(2500, int(good.sum())), replace=False)
    xl = np.log10(mug)
    f.xlim(xl.min() - 0.1, xl.max() + 0.1)
    f.ylim(math.log10(max(disp.min(), 1e-5)) - 0.1, math.log10(disp.max()) + 0.1)
    f.axes(xticks=[0, 1, 2, 3, 4, 5], yticks=[-5, -4, -3, -2, -1, 0, 1],
           xlabel="mean normalized count", ylabel="dispersion",
           xfmt=lambda v: f"1e{v:.0f}", yfmt=lambda v: f"1e{v:.0f}")
    for i in idx:
        f.point(xl[i], math.log10(max(disp[i], 1e-5)), r=1.6,
                fill=series_color(0), opacity=0.4)
    for i in idx:
        f.point(xl[i], math.log10(max(disp_shrunk[i], 1e-5)), r=1.6,
                fill=series_color(1), opacity=0.45)
    o = np.argsort(mug)
    f.path([(math.log10(mug[i]), math.log10(max(trend[i], 1e-5))) for i in o],
           stroke="currentColor", width=2.0)
    f.legend([("gene-wise estimate", series_color(0), "circle"),
              ("after shrinkage", series_color(1), "circle"),
              ("fitted trend", "currentColor", None)],
             x=f.pl + 18, y=f.pt + 20)
    f.save("classical-eb-dispersion.svg",
           f"Gene-wise dispersion against mean normalized count for "
           f"{int(good.sum()):,} genes in the five real K562 libraries, with the "
           f"fitted mean-dispersion trend and the shrunk estimates. The "
           f"interquartile range of the dispersions narrows from "
           f"{np.subtract(*np.percentile(disp, [75, 25])):.4f} to "
           f"{np.subtract(*np.percentile(disp_shrunk, [75, 25])):.4f} while the "
           f"trend itself is unchanged.")


if __name__ == "__main__":
    main()
