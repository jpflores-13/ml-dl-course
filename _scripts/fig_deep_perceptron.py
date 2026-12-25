"""A boundary one layer cannot draw, and the smallest network that can.

Teaching example: a regulatory element bound by either of two factors on its
own, and silent when both are present (they compete for overlapping sites).
Features are "motif A present" and "motif B present", both 0 or 1.

We fit logistic regression on the four cases and report the best it can do,
then evaluate a two-unit ReLU network whose weights are written out by hand.

Outputs:
  _generated/deep_perceptron.json
  _generated/deep_xor_boundary.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, SENTINEL, save_svg
import matplotlib.pyplot as plt

X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
y = np.array([0.0, 1.0, 1.0, 0.0])
CASES = ["neither motif", "motif A only", "motif B only", "both motifs"]


def sig(z):
    return 1 / (1 + np.exp(-z))


def bce(p, t):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean(-(t * np.log(p) + (1 - t) * np.log(1 - p))))


# ---- logistic regression -------------------------------------------------
w = np.zeros(2)
b = 0.0
lr, steps = 0.5, 20000
for _ in range(steps):
    p = sig(X @ w + b)
    g = (p - y) / len(y)
    w -= lr * (X.T @ g)
    b -= lr * float(g.sum())
p_lr = sig(X @ w + b)
acc_lr = float(np.mean((p_lr > 0.5) == (y > 0.5)))
print("logistic regression after", steps, "steps:")
print("  weights", np.round(w, 6), "intercept", round(b, 6))
print("  predictions", np.round(p_lr, 4), "loss", round(bce(p_lr, y), 6),
      "accuracy", acc_lr)

# ---- two hidden ReLU units, weights written by hand ----------------------
W1 = np.array([[1.0, 1.0], [1.0, 1.0]])
b1 = np.array([0.0, -1.0])
W2 = np.array([1.0, -2.0])
b2 = 0.0
H = np.maximum(X @ W1.T + b1, 0)
out = H @ W2 + b2
print("\ntwo-unit ReLU network, weights set by hand:")
for case, xr, h, o, t in zip(CASES, X, H, out, y):
    print(f"  {case:<14} x={xr.tolist()}  hidden={h.tolist()}  output={o:.1f}  target={t:.0f}")
acc_mlp = float(np.mean((out > 0.5) == (y > 0.5)))
print("  accuracy", acc_mlp)

# ---- figure --------------------------------------------------------------
gx = np.linspace(-0.35, 1.35, 300)
GX, GY = np.meshgrid(gx, gx)
P = np.stack([GX.ravel(), GY.ravel()], axis=1)
surf_lr = sig(P @ w + b).reshape(GX.shape)
surf_mlp = (np.maximum(P @ W1.T + b1, 0) @ W2 + b2).reshape(GX.shape)

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
for ax, surf, title in zip(
        axes, (surf_lr, surf_mlp),
        ("one layer: no line separates them", "two hidden units: it fits")):
    ax.contourf(GX, GY, surf, levels=[-10, 0.5, 10],
                colors=[OK["sky"], OK["orange"]], alpha=0.3)
    ax.contour(GX, GY, surf, levels=[0.5], colors=[SENTINEL], linewidths=1.0)
    for xr, t in zip(X, y):
        ax.plot(xr[0], xr[1], "o" if t > 0.5 else "s", ms=11,
                color=OK["vermillion"] if t > 0.5 else OK["blue"])
        ax.annotate("active" if t > 0.5 else "silent", xr,
                    textcoords="offset points", xytext=(0, 14),
                    ha="center", fontsize=8)
    ax.set_xticks([0, 1], ["absent", "present"], fontsize=8)
    ax.set_yticks([0, 1], ["absent", "present"], fontsize=8)
    ax.set_xlabel("motif A")
    ax.set_ylabel("motif B")
    ax.set_title(title, fontsize=10)
save_svg(fig, "deep_xor_boundary")

json.dump({
    "X": X.tolist(), "y": y.tolist(), "cases": CASES,
    "logistic": {"w": w.tolist(), "b": b, "p": p_lr.tolist(),
                 "loss": bce(p_lr, y), "accuracy": acc_lr, "steps": steps},
    "mlp": {"W1": W1.tolist(), "b1": b1.tolist(), "W2": W2.tolist(), "b2": b2,
            "hidden": H.tolist(), "output": out.tolist(), "accuracy": acc_mlp},
}, open(GEN / "deep_perceptron.json", "w"), indent=1)
