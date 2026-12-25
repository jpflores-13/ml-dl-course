#!/usr/bin/env python3
"""The 1:100 imbalance worked example in foundations/09.

A deterministic teaching example, labeled as one in the page: 100 positives
and 10,000 negatives whose scores are the evenly spaced quantiles of two
normal distributions (no random draws, so the numbers are the same on every
machine). The positives are shifted by two standard deviations, which is about
what a decent sequence classifier manages on held-out peaks.

Everything the page quotes -- auROC, auPRC, the confusion matrix at one
threshold, precision, recall, F1, MCC, the PR baseline -- is computed here.

Outputs:
  _generated/foundations_eval.json
  _generated/foundations_eval_roc_pr.svg    the ROC and the PR curve side by side
  _generated/foundations_eval_scores.svg    the two score distributions
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_foundations_common import OK, save_svg, save_values  # noqa: E402

N_POS, N_NEG = 100, 10_000
SHIFT = 2.0          # positives sit two SDs above negatives
THRESHOLD = 2.0      # the score cut the page works through


def quantiles(n, loc):
    """Evenly spaced quantiles of N(loc, 1): deterministic, no RNG."""
    probs = (np.arange(1, n + 1) - 0.5) / n
    return norm.ppf(probs, loc=loc, scale=1.0)


def confusion(scores, labels, threshold):
    called = scores >= threshold
    tp = int(((called == 1) & (labels == 1)).sum())
    fp = int(((called == 1) & (labels == 0)).sum())
    fn = int(((called == 0) & (labels == 1)).sum())
    tn = int(((called == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp)
    f1 = 2 * precision * recall / (precision + recall)
    return {
        "threshold": threshold,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "fpr": round(fp / (fp + tn), 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / len(labels), 4),
        "mcc": round(float(matthews_corrcoef(labels, called.astype(int))), 4),
    }


def main():
    pos = quantiles(N_POS, SHIFT)
    neg = quantiles(N_NEG, 0.0)
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(N_POS, dtype=int), np.zeros(N_NEG, dtype=int)])

    auroc = float(roc_auc_score(labels, scores))
    auprc = float(average_precision_score(labels, scores))
    baseline = N_POS / (N_POS + N_NEG)

    # The same classifier scored on a balanced sample of the same two
    # distributions: auROC does not move, auPRC does.
    bal_scores = np.concatenate([pos, quantiles(N_POS, 0.0)])
    bal_labels = np.concatenate([np.ones(N_POS, dtype=int), np.zeros(N_POS, dtype=int)])
    auroc_bal = float(roc_auc_score(bal_labels, bal_scores))
    auprc_bal = float(average_precision_score(bal_labels, bal_scores))

    res = {
        "n_pos": N_POS,
        "n_neg": N_NEG,
        "ratio": f"1:{N_NEG // N_POS}",
        "shift_sd": SHIFT,
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "pr_baseline": round(baseline, 4),
        "auprc_over_baseline": round(auprc / baseline, 2),
        "balanced": {
            "n_pos": N_POS, "n_neg": N_POS,
            "auroc": round(auroc_bal, 4),
            "auprc": round(auprc_bal, 4),
            "pr_baseline": 0.5,
        },
        "at_threshold": confusion(scores, labels, THRESHOLD),
        "all_negative_accuracy": round(N_NEG / (N_POS + N_NEG), 4),
    }

    # precision at the threshold that recovers half the positives
    fpr, tpr, roc_thr = roc_curve(labels, scores)
    prec, rec, pr_thr = precision_recall_curve(labels, scores)
    i = int(np.argmin(np.abs(rec - 0.5)))
    res["at_recall_50"] = {
        "recall": round(float(rec[i]), 4),
        "precision": round(float(prec[i]), 4),
        "false_positives_per_true": round(float(1 / prec[i] - 1), 1),
    }

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    axes[0].plot(fpr, tpr, color=OK["blue"], lw=1.8)
    axes[0].plot([0, 1], [0, 1], color=OK["purple"], lw=1.0, ls=(0, (4, 3)))
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate (recall)")
    axes[0].set_title(f"ROC: auROC {auroc:.2f}")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)

    axes[1].plot(rec, prec, color=OK["vermillion"], lw=1.8)
    axes[1].axhline(baseline, color=OK["purple"], lw=1.0, ls=(0, (4, 3)))
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title(f"Precision-recall: auPRC {auprc:.2f}")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].annotate(f"chance = {baseline:.2f}", xy=(0.45, baseline + 0.04),
                     color=OK["purple"], fontsize=9)
    save_svg(fig, "foundations_eval_roc_pr")

    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    bins = np.linspace(-4.5, 5.0, 60)
    ax.hist(neg, bins=bins, color=OK["blue"], alpha=0.75,
            label=f"{N_NEG:,} negatives", lw=0)
    ax.hist(pos, bins=bins, color=OK["orange"], alpha=0.9,
            label=f"{N_POS} positives", lw=0)
    ax.axvline(THRESHOLD, color=OK["vermillion"], lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("model score")
    ax.set_ylabel("windows (log scale)")
    ax.legend(loc="upper right", fontsize=9)
    ax.annotate("threshold", xy=(THRESHOLD + 0.15, 1500),
                color=OK["vermillion"], fontsize=9)
    save_svg(fig, "foundations_eval_scores")

    # ---- calibration and multiple testing, on the same scores
    # A one-sided p-value per window under the negative model, then
    # Benjamini-Hochberg, so the page can count discoveries three ways.
    pvals = 1.0 - norm.cdf(scores)
    order = np.argsort(pvals)
    m = len(pvals)
    ranked = pvals[order]
    bh = ranked * m / np.arange(1, m + 1)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    q = np.empty_like(bh)
    q[order] = np.minimum(bh, 1.0)
    raw_hits = int((pvals <= 0.05).sum())
    bonf_hits = int((pvals <= 0.05 / m).sum())
    bh_hits = int((q <= 0.05).sum())
    res["testing"] = {
        "n_tests": m,
        "raw_p05_hits": raw_hits,
        "raw_p05_true_hits": int(((pvals <= 0.05) & (labels == 1)).sum()),
        "raw_p05_false_hits": int(((pvals <= 0.05) & (labels == 0)).sum()),
        "expected_false_at_p05": round(0.05 * N_NEG, 1),
        "bonferroni_threshold": float(f"{0.05 / m:.3g}"),
        "bonferroni_hits": bonf_hits,
        "bonferroni_true_hits": int(((pvals <= 0.05 / m) & (labels == 1)).sum()),
        "bh_q05_hits": bh_hits,
        "bh_q05_true_hits": int(((q <= 0.05) & (labels == 1)).sum()),
        "bh_q05_false_hits": int(((q <= 0.05) & (labels == 0)).sum()),
    }
    if bh_hits:
        res["testing"]["bh_q05_observed_fdr"] = round(
            res["testing"]["bh_q05_false_hits"] / bh_hits, 4)

    # ---- calibration: a score turned into a probability the easy, wrong way.
    # The logistic curve is fitted on a balanced sample and then applied to the
    # 1:100 set, which is exactly what happens when a model is trained on
    # matched negatives and run genome-wide.
    from sklearn.linear_model import LogisticRegression
    cal = LogisticRegression().fit(bal_scores.reshape(-1, 1), bal_labels)
    predicted = cal.predict_proba(scores.reshape(-1, 1))[:, 1]
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(predicted, edges) - 1, 0, 9)
    bin_pred, bin_obs, bin_n = [], [], []
    for b in range(10):
        sel = idx == b
        if sel.sum() == 0:
            bin_pred.append(None); bin_obs.append(None); bin_n.append(0); continue
        bin_pred.append(round(float(predicted[sel].mean()), 4))
        bin_obs.append(round(float(labels[sel].mean()), 4))
        bin_n.append(int(sel.sum()))
    res["calibration"] = {
        "fit_on": "balanced sample (100 positives, 100 negatives)",
        "applied_to": "the 1:100 set",
        "bin_predicted": bin_pred,
        "bin_observed": bin_obs,
        "bin_n": bin_n,
        "mean_predicted": round(float(predicted.mean()), 4),
        "mean_observed": round(float(labels.mean()), 4),
    }

    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.plot([0, 1], [0, 1], color=OK["purple"], lw=1.0, ls=(0, (4, 3)),
            label="perfectly calibrated")
    xs = [p for p in bin_pred if p is not None]
    ys = [o for p, o in zip(bin_pred, bin_obs) if p is not None]
    ax.plot(xs, ys, color=OK["blue"], lw=1.8, marker="o", ms=5,
            label="trained on matched negatives")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed fraction bound")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=9)
    save_svg(fig, "foundations_eval_calibration")

    save_values("foundations_eval", res)
    print({k: res[k] for k in ("auroc", "auprc", "pr_baseline")})
    print(res["at_threshold"])
    print(res["at_recall_50"], res["balanced"])
    print(res["testing"])
    print({k: res["calibration"][k] for k in ("mean_predicted", "mean_observed")})


if __name__ == "__main__":
    main()
