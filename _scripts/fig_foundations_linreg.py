#!/usr/bin/env python3
"""Least squares on the five-point teaching example in foundations/02.

Five invented (promoter accessibility, log2 expression) pairs, labeled as a
teaching example in the page. Everything the page quotes is computed here.

Outputs:
  _generated/foundations_linreg.json
  _generated/foundations_linreg_fit.svg        points, line, residual drops
  _generated/foundations_linreg_r2.svg         same data, mean model vs fitted
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_foundations_common import OK, save_svg, save_values  # noqa: E402

X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])      # ATAC signal at the promoter, arbitrary units
Y = np.array([2.0, 4.0, 5.0, 4.0, 7.0])      # log2 expression of the nearest gene


def fit(x, y):
    xbar, ybar = x.mean(), y.mean()
    sxy = float(((x - xbar) * (y - ybar)).sum())
    sxx = float(((x - xbar) ** 2).sum())
    slope = sxy / sxx
    intercept = float(ybar - slope * xbar)
    fitted = intercept + slope * x
    resid = y - fitted
    sse = float((resid ** 2).sum())
    sst = float(((y - ybar) ** 2).sum())
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "x_mean": float(xbar),
        "y_mean": float(ybar),
        "sxy": sxy,
        "sxx": sxx,
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
        "fitted": [round(v, 2) for v in fitted],
        "residuals": [round(v, 2) for v in resid],
        "sse": round(sse, 2),
        "sst": round(sst, 2),
        "r2": round(1 - sse / sst, 4),
        "pearson_r": round(float(np.corrcoef(x, y)[0, 1]), 4),
        "residual_sd": round(float(np.sqrt(sse / (len(x) - 2))), 3),
    }


def main():
    res = fit(X, Y)
    grid = np.linspace(0.5, 5.5, 100)
    line = res["intercept"] + res["slope"] * grid

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(grid, line, color=OK["blue"], lw=1.8, zorder=1)
    for xi, yi, fi in zip(X, Y, res["fitted"]):
        ax.plot([xi, xi], [yi, fi], color=OK["vermillion"], lw=1.4, zorder=2)
    ax.scatter(X, Y, s=42, color=OK["orange"], zorder=3, edgecolor="none")
    ax.set_xlabel("promoter accessibility (arbitrary units)")
    ax.set_ylabel("log2 expression")
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(1, 8)
    ax.annotate(
        f"y = {res['intercept']:.1f} + {res['slope']:.1f}x",
        xy=(0.7, 7.3), color=OK["blue"], fontsize=10,
    )
    save_svg(fig, "foundations_linreg_fit")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (label, pred, ss) in zip(
        axes,
        [
            ("mean only", np.full_like(X, res["y_mean"]), res["sst"]),
            ("fitted line", np.array(res["fitted"]), res["sse"]),
        ],
    ):
        ax.plot(grid, np.full_like(grid, res["y_mean"]) if label == "mean only"
                else res["intercept"] + res["slope"] * grid,
                color=OK["blue"], lw=1.6, zorder=1)
        for xi, yi, pi in zip(X, Y, pred):
            ax.plot([xi, xi], [yi, pi], color=OK["vermillion"], lw=1.4, zorder=2)
        ax.scatter(X, Y, s=36, color=OK["orange"], zorder=3, edgecolor="none")
        ax.set_title(f"{label}: squared error {ss:.1f}")
        ax.set_xlabel("promoter accessibility")
    axes[0].set_ylabel("log2 expression")
    save_svg(fig, "foundations_linreg_r2")

    save_values("foundations_linreg", res)
    print({k: res[k] for k in ("slope", "intercept", "sse", "sst", "r2", "pearson_r")})


if __name__ == "__main__":
    main()
