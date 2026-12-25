#!/usr/bin/env python3
"""The logistic regression worked example in foundations/03.

Teaching example, labeled as one in the page: twelve candidate CTCF sites, each
with the motif score it got from the six-base teaching PWM built in
foundations/04, and whether ChIP called it bound. The page uses the fitted
coefficients, the score at which the model says 50-50, and the odds ratio per
bit.

Outputs:
  _generated/foundations_logistic.json
  _generated/foundations_logistic_sigmoid.svg   fitted curve, points, boundary
  _generated/foundations_logistic_oddsladder.svg  probability / odds / log-odds
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_foundations_common import OK, save_svg, save_values  # noqa: E402

# motif score in bits (from the teaching PWM) and the ChIP call
SCORES = np.array([1.2, 2.4, 3.1, 4.0, 4.6, 5.2, 6.0, 6.7, 7.4, 8.1, 9.0, 10.0])
BOUND = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1])


def main():
    x = SCORES.reshape(-1, 1)
    model = LogisticRegression(alpha=1e-6, solver="lbfgs").fit(x, BOUND)
    b1 = float(model.coef_[0][0])
    b0 = float(model.intercept_[0])
    boundary = -b0 / b1

    grid = np.linspace(0, 11, 300)
    prob = model.predict_proba(grid.reshape(-1, 1))[:, 1]

    def p_at(score):
        return float(model.predict_proba([[score]])[0, 1])

    res = {
        "scores": SCORES.tolist(),
        "bound": BOUND.tolist(),
        "n": int(len(SCORES)),
        "n_bound": int(BOUND.sum()),
        "intercept": round(b0, 3),
        "slope_per_bit": round(b1, 3),
        "odds_ratio_per_bit": round(float(np.exp(b1)), 3),
        "odds_ratio_per_2_bits": round(float(np.exp(2 * b1)), 3),
        "boundary_score": round(boundary, 2),
        "p_at_5_bits": round(p_at(5.0), 3),
        "p_at_7_bits": round(p_at(7.0), 3),
        "p_at_10_bits": round(p_at(10.0), 3),
        "log_likelihood": round(float(
            np.sum(BOUND * np.log(model.predict_proba(x)[:, 1])
                   + (1 - BOUND) * np.log(model.predict_proba(x)[:, 0]))), 3),
    }
    # the odds ladder the page tabulates
    probs = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    res["odds_ladder"] = [
        {"p": p, "odds": round(p / (1 - p), 3), "log_odds": round(float(np.log(p / (1 - p))), 3)}
        for p in probs
    ]

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot(grid, prob, color=OK["blue"], lw=1.8)
    ax.axhline(0.5, color=OK["purple"], lw=1.0, ls=(0, (4, 3)))
    ax.axvline(boundary, color=OK["vermillion"], lw=1.4)
    ax.scatter(SCORES[BOUND == 1], np.ones(int(BOUND.sum())) * 1.0,
               color=OK["orange"], s=40, label="bound", edgecolor="none")
    ax.scatter(SCORES[BOUND == 0], np.zeros(int((1 - BOUND).sum())),
               color=OK["green"], s=40, label="not bound", marker="s", edgecolor="none")
    ax.set_xlabel("motif score (bits)")
    ax.set_ylabel("probability bound")
    ax.set_ylim(-0.08, 1.08)
    ax.set_xlim(0, 11)
    ax.annotate(f"boundary {boundary:.1f} bits", xy=(boundary + 0.2, 0.08),
                color=OK["vermillion"], fontsize=9)
    ax.legend(loc="upper left", fontsize=9)
    save_svg(fig, "foundations_logistic_sigmoid")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
    p = np.linspace(0.005, 0.995, 400)
    axes[0].plot(p, p, color=OK["blue"], lw=1.8)
    axes[0].set_title("probability")
    axes[0].set_ylim(0, 1)
    axes[1].plot(p, p / (1 - p), color=OK["orange"], lw=1.8)
    axes[1].set_title("odds")
    axes[1].set_ylim(0, 10)
    axes[2].plot(p, np.log(p / (1 - p)), color=OK["vermillion"], lw=1.8)
    axes[2].axhline(0, color=OK["purple"], lw=0.8, ls=(0, (4, 3)))
    axes[2].set_title("log-odds")
    for ax in axes:
        ax.set_xlabel("p")
        ax.set_xlim(0, 1)
    save_svg(fig, "foundations_logistic_oddsladder")

    save_values("foundations_logistic", res)
    print({k: res[k] for k in ("intercept", "slope_per_bit", "odds_ratio_per_bit",
                               "boundary_score", "p_at_5_bits", "p_at_7_bits")})


if __name__ == "__main__":
    main()
