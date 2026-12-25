#!/usr/bin/env python3
"""Counts, links and overdispersion for foundations/06.

Two pieces:

1. The mean-variance relationship, drawn analytically. Poisson has variance
   equal to the mean. The negative binomial used by DESeq2 and edgeR adds a
   dispersion term, so variance = mu + alpha * mu^2. Nothing is fitted here;
   the curves are the formulas.
2. A small counts teaching example, labeled as one in the page: ten windows,
   a covariate, and read counts. Ordinary least squares and a Poisson GLM with
   a log link are both fitted, so the page can show where the straight-line fit
   goes wrong (predictions below zero, residual spread growing with the mean).

Outputs:
  _generated/foundations_glm.json
  _generated/foundations_glm_meanvar.svg
  _generated/foundations_glm_links.svg
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, PoissonRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_foundations_common import OK, save_svg, save_values  # noqa: E402

# distance from the TSS, in kb, and the reads in that window
DIST = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
COUNTS = np.array([182, 96, 61, 34, 19, 11, 6, 4, 2, 1])
DISPERSIONS = (0.05, 0.2, 0.5)


def main():
    x = DIST.reshape(-1, 1)
    ols = LinearRegression().fit(x, COUNTS)
    pois = PoissonRegressor(alpha=0.0, max_iter=1000).fit(x, COUNTS)

    grid = np.linspace(-1, 13, 200)
    ols_pred = ols.predict(grid.reshape(-1, 1))
    pois_pred = pois.predict(grid.reshape(-1, 1))

    first_negative = next((float(round(g, 2)) for g, v in zip(grid, ols_pred) if v < 0), None)

    res = {
        "distance_kb": DIST.tolist(),
        "counts": COUNTS.tolist(),
        "ols": {
            "intercept": round(float(ols.intercept_), 2),
            "slope_per_kb": round(float(ols.coef_[0]), 2),
            "fitted": [round(float(v), 1) for v in ols.predict(x)],
            "residuals": [round(float(v), 1) for v in COUNTS - ols.predict(x)],
            "first_negative_prediction_kb": first_negative,
            "prediction_at_12kb": round(float(ols.predict([[12.0]])[0]), 1),
        },
        "poisson_log_link": {
            "intercept": round(float(pois.intercept_), 3),
            "slope_per_kb": round(float(pois.coef_[0]), 3),
            "fold_change_per_kb": round(float(np.exp(pois.coef_[0])), 3),
            "halving_distance_kb": round(float(np.log(2) / -pois.coef_[0]), 2),
            "fitted": [round(float(v), 1) for v in pois.predict(x)],
            "prediction_at_12kb": round(float(pois.predict([[12.0]])[0]), 2),
        },
        "mean_variance": {
            "note": "variance of a negative binomial at mu, by dispersion",
            "mu": [10, 100, 1000],
            "poisson_variance": [10, 100, 1000],
            "nb_variance": {
                str(a): [round(m + a * m ** 2, 1) for m in (10, 100, 1000)]
                for a in DISPERSIONS
            },
            "nb_sd_over_poisson_sd_at_1000": {
                str(a): round(float(np.sqrt(1000 + a * 1000 ** 2) / np.sqrt(1000)), 2)
                for a in DISPERSIONS
            },
        },
    }

    import matplotlib.pyplot as plt

    mu = np.logspace(0, 4, 200)
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.plot(mu, mu, color=OK["blue"], lw=1.8, label="Poisson: variance = mean")
    styles = [(0, (5, 2)), (0, (3, 2)), (0, (1, 2))]
    for a, style in zip(DISPERSIONS, styles):
        ax.plot(mu, mu + a * mu ** 2, color=OK["vermillion"], lw=1.6, ls=style,
                label=f"negative binomial, dispersion {a}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean count for a gene")
    ax.set_ylabel("variance across replicates")
    ax.legend(loc="upper left", fontsize=8)
    save_svg(fig, "foundations_glm_meanvar")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    axes[0].axhline(0, color=OK["purple"], lw=0.8)
    axes[0].plot(grid, ols_pred, color=OK["vermillion"], lw=1.8,
                 label="least squares")
    axes[0].plot(grid, pois_pred, color=OK["blue"], lw=1.8,
                 label="Poisson, log link")
    axes[0].scatter(DIST, COUNTS, s=36, color=OK["orange"], edgecolor="none", zorder=3)
    axes[0].set_xlabel("distance from TSS (kb)")
    axes[0].set_ylabel("reads in window")
    axes[0].set_ylim(-60, 200)
    axes[0].legend(loc="upper right", fontsize=9)

    axes[1].axhline(0, color=OK["purple"], lw=0.8)
    axes[1].scatter(ols.predict(x), COUNTS - ols.predict(x), s=36,
                    color=OK["vermillion"], edgecolor="none", label="least squares")
    axes[1].scatter(pois.predict(x), COUNTS - pois.predict(x), s=36,
                    color=OK["blue"], edgecolor="none", marker="s",
                    label="Poisson, log link")
    axes[1].set_xlabel("fitted count")
    axes[1].set_ylabel("residual")
    axes[1].legend(loc="lower right", fontsize=9)
    save_svg(fig, "foundations_glm_links")

    save_values("foundations_glm", res)
    print(res["ols"])
    print(res["poisson_log_link"])
    print(res["mean_variance"]["nb_variance"])


if __name__ == "__main__":
    main()
