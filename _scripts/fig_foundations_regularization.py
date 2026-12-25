#!/usr/bin/env python3
"""Ridge, lasso and elastic net on the teaching design in foundations/05.

Teaching example, labeled as one in the page. Twenty-four promoters, twelve
measured features, three of which actually drive the response. Features and
response are built from fixed arithmetic patterns, not random draws, so the
coefficient paths are identical on every machine.

Outputs:
  _generated/foundations_regularization.json
  _generated/foundations_reg_paths.svg       lasso and ridge coefficient paths
  _generated/foundations_reg_nonzero.svg     features kept vs penalty strength
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge, lasso_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_foundations_common import OK, save_svg, save_values  # noqa: E402

N, P = 24, 12
TRUE = {0: 2.0, 1: -1.5, 2: 1.0}     # feature index -> coefficient


def build():
    """A deterministic design: feature j is a fixed sinusoid of the row index,
    with a different period per feature, standardized. No random numbers."""
    rows = np.arange(N, dtype=float)
    cols = []
    for j in range(P):
        period = 3.0 + 1.37 * j
        cols.append(np.sin(2 * np.pi * rows / period + 0.5 * j))
    X = np.column_stack(cols)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    y = sum(c * X[:, j] for j, c in TRUE.items())
    # a fixed, repeating wobble standing in for measurement error
    y = y + 0.35 * np.array([1, -1, 0.5, -0.5] * (N // 4))
    return X, y


def main():
    X, y = build()
    ols = LinearRegression().fit(X, y)

    alphas, coefs, _ = lasso_path(X, y, alphas=60, eps=1e-3)
    nonzero = (np.abs(coefs) > 1e-8).sum(axis=0)

    ridge_alphas = np.logspace(-3, 3, 60)
    ridge_coefs = np.column_stack(
        [Ridge(alpha=a).fit(X, y).coef_ for a in ridge_alphas]
    )

    lasso_mid = Lasso(alpha=0.1).fit(X, y)
    enet = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(X, y)
    ridge_mid = Ridge(alpha=1.0).fit(X, y)

    def summarize(model, name, alpha):
        c = model.coef_
        return {
            "model": name,
            "alpha": alpha,
            "coefficients": [round(float(v), 3) for v in c],
            "n_nonzero": int((np.abs(c) > 1e-8).sum()),
            "kept": [int(j) for j in np.flatnonzero(np.abs(c) > 1e-8)],
            "train_mse": round(float(np.mean((y - model.predict(X)) ** 2)), 4),
        }

    res = {
        "n": N,
        "p": P,
        "true_coefficients": {str(k): v for k, v in TRUE.items()},
        "ols": summarize(ols, "ordinary least squares", 0.0),
        "ridge": summarize(ridge_mid, "ridge", 1.0),
        "lasso": summarize(lasso_mid, "lasso", 0.1),
        "elastic_net": summarize(enet, "elastic net (l1_ratio 0.5)", 0.1),
        "lasso_alpha_for_three_features": None,
        "lasso_largest_alpha": round(float(alphas.max()), 4),
    }
    for a, k in zip(alphas, nonzero):
        if k == 3:
            res["lasso_alpha_for_three_features"] = round(float(a), 4)
            fitted = Lasso(alpha=float(a)).fit(X, y)
            res["lasso_at_three"] = summarize(fitted, "lasso", round(float(a), 4))
            break

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    palette = [OK["blue"], OK["orange"], OK["green"]]
    for j in range(P):
        is_true = j in TRUE
        color = palette[list(TRUE).index(j)] if is_true else OK["purple"]
        axes[0].plot(alphas, coefs[j], color=color, lw=1.8 if is_true else 0.9,
                     alpha=1.0 if is_true else 0.45,
                     ls="-" if is_true else (0, (3, 2)))
        axes[1].plot(ridge_alphas, ridge_coefs[j], color=color,
                     lw=1.8 if is_true else 0.9,
                     alpha=1.0 if is_true else 0.45,
                     ls="-" if is_true else (0, (3, 2)))
    for ax, title in zip(axes, ["lasso", "ridge"]):
        ax.set_xscale("log")
        ax.axhline(0, color=OK["purple"], lw=0.8)
        ax.set_xlabel("penalty strength")
        ax.set_title(title)
    axes[0].set_ylabel("coefficient")
    axes[0].annotate("three real features, solid", xy=(0.04, 0.03),
                     xycoords="axes fraction", fontsize=9)
    save_svg(fig, "foundations_reg_paths")

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.step(alphas, nonzero, where="post", color=OK["blue"], lw=1.8)
    ax.axhline(len(TRUE), color=OK["vermillion"], lw=1.0, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_xlabel("lasso penalty strength")
    ax.set_ylabel("features with a non-zero coefficient")
    ax.annotate(f"{len(TRUE)} real features", xy=(alphas.min(), len(TRUE) + 0.4),
                color=OK["vermillion"], fontsize=9)
    save_svg(fig, "foundations_reg_nonzero")

    save_values("foundations_regularization", res)
    print("ols nonzero", res["ols"]["n_nonzero"], "train mse", res["ols"]["train_mse"])
    print("lasso", res["lasso"]["kept"], res["lasso"]["coefficients"][:4])
    print("at three features: alpha", res["lasso_alpha_for_three_features"],
          res.get("lasso_at_three", {}).get("kept"))
    print("ridge nonzero", res["ridge"]["n_nonzero"])


if __name__ == "__main__":
    main()
