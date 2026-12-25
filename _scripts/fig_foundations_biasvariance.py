#!/usr/bin/env python3
"""The bias-variance dial in foundations/07.

Teaching example, labeled as one in the page. A smooth curve sampled at
forty evenly spaced points, with a fixed, non-repeating offset standing in for
measurement error (no random draws). Polynomials of growing degree are fitted to the first
half of the points and scored on the second half, which is the same split
logic as a held-out chromosome.

Outputs:
  _generated/foundations_biasvariance.json
  _generated/foundations_bv_fits.svg      three fits: too stiff, about right, too flexible
  _generated/foundations_bv_curve.svg     train and test error against degree
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_foundations_common import OK, save_svg, save_values  # noqa: E402

N = 40
DEGREES = list(range(0, 13))
SHOW = (1, 5, 12)



def truth(x):
    return np.sin(1.6 * x) + 0.25 * x


def wobble(x):
    """A fixed, reproducible stand-in for measurement error: a sum of two
    sinusoids whose periods do not line up with the sampling, so it looks like
    scatter without any random numbers."""
    return 0.20 * np.sin(7.3 * x + 1.1) + 0.12 * np.sin(17.9 * x + 0.4)


def build():
    x = np.linspace(0, 4, N)
    y = truth(x) + wobble(x)
    train = np.arange(0, N, 2)
    test = np.arange(1, N, 2)
    return x, y, train, test


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def main():
    x, y, train, test = build()
    rows = []
    for d in DEGREES:
        coefs = np.polyfit(x[train], y[train], d)
        fit = np.poly1d(coefs)
        rows.append(
            {
                "degree": d,
                "n_parameters": d + 1,
                "train_mse": round(mse(fit(x[train]), y[train]), 4),
                "test_mse": round(mse(fit(x[test]), y[test]), 4),
            }
        )
    best = min(rows, key=lambda r: r["test_mse"])
    res = {
        "n_points": N,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "rows": rows,
        "best_degree": best["degree"],
        "best_test_mse": best["test_mse"],
        "degree_1": next(r for r in rows if r["degree"] == 1),
        "degree_5": next(r for r in rows if r["degree"] == 5),
        "degree_12": next(r for r in rows if r["degree"] == 12),
    }
    res["test_mse_ratio_12_over_best"] = round(
        res["degree_12"]["test_mse"] / best["test_mse"], 1)

    import matplotlib.pyplot as plt

    grid = np.linspace(-0.1, 4.1, 400)
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.9), sharey=True)
    titles = ["too stiff", "about right", "too flexible"]
    for ax, d, title in zip(axes, SHOW, titles):
        fit = np.poly1d(np.polyfit(x[train], y[train], d))
        ax.plot(grid, truth(grid), color=OK["purple"], lw=1.0, ls=(0, (4, 3)))
        ax.plot(grid, fit(grid), color=OK["blue"], lw=1.8)
        ax.scatter(x[train], y[train], s=32, color=OK["orange"], edgecolor="none", zorder=3)
        ax.scatter(x[test], y[test], s=32, color=OK["green"], marker="s",
                   edgecolor="none", zorder=3)
        row = next(r for r in rows if r["degree"] == d)
        ax.set_title(f"degree {d}: {title}\ntrain {row['train_mse']:.3f} / "
                     f"test {row['test_mse']:.3f}", fontsize=9)
        ax.set_ylim(-1.8, 2.8)
        ax.set_xlabel("feature")
    axes[0].set_ylabel("response")
    save_svg(fig, "foundations_bv_fits")

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot([r["degree"] for r in rows], [r["train_mse"] for r in rows],
            color=OK["blue"], lw=1.8, marker="o", ms=4, label="training error")
    ax.plot([r["degree"] for r in rows], [r["test_mse"] for r in rows],
            color=OK["vermillion"], lw=1.8, marker="s", ms=4, label="held-out error")
    ax.axvline(best["degree"], color=OK["purple"], lw=1.0, ls=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_xlabel("polynomial degree (capacity)")
    ax.set_ylabel("mean squared error (log scale)")
    ax.legend(loc="upper center", fontsize=9)
    ax.annotate(f"best held-out error at degree {best['degree']}",
                xy=(best["degree"] + 0.15, min(r["test_mse"] for r in rows) * 1.6),
                color=OK["purple"], fontsize=9)
    save_svg(fig, "foundations_bv_curve")

    save_values("foundations_biasvariance", res)
    for r in rows:
        print(r)
    print("best", best, "ratio", res["test_mse_ratio_12_over_best"])


if __name__ == "__main__":
    main()
