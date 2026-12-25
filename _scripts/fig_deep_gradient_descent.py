"""Gradient descent worked by hand on two parameters.

Teaching example (invented, five peaks): x is the best PWM log-odds score in a
peak, y is log2 normalized ATAC coverage. We fit y = w*x + b by minimizing mean
squared error, and print every intermediate number so the page can quote them.

Outputs:
  _generated/deep_gd_steps.json        the step-by-step table
  _generated/deep_gd_surface.svg       loss surface with the descent path
  _generated/deep_gd_learning_rates.svg  three learning rates
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, save_svg
import matplotlib.pyplot as plt

x = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
y = np.array([1.0, 1.8, 2.9, 3.4, 4.4])
n = len(x)


def loss(w, b):
    return float(np.mean((y - (w * x + b)) ** 2))


def grads(w, b):
    r = y - (w * x + b)
    return float(-2.0 / n * np.sum(x * r)), float(-2.0 / n * np.sum(r))


def run(lr, n_steps, w0=0.0, b0=0.0):
    w, b = w0, b0
    rows = [{"step": 0, "w": w, "b": b, "loss": loss(w, b),
             "dw": grads(w, b)[0], "db": grads(w, b)[1]}]
    for s in range(1, n_steps + 1):
        dw, db = grads(w, b)
        w, b = w - lr * dw, b - lr * db
        gw, gb = grads(w, b)
        rows.append({"step": s, "w": w, "b": b, "loss": loss(w, b),
                     "dw": gw, "db": gb})
    return rows


LR = 0.01
steps = run(LR, 4)

# closed-form least squares solution, for comparison
A = np.vstack([x, np.ones_like(x)]).T
w_ls, b_ls = np.linalg.lstsq(A, y, rcond=None)[0]

# largest stable learning rate for the w direction: 2 / curvature
curv_w = float(2.0 / n * np.sum(x ** 2))
lr_max = 2.0 / curv_w

out = {
    "x": x.tolist(), "y": y.tolist(), "n": n,
    "learning_rate": LR,
    "steps": steps,
    "least_squares": {"w": float(w_ls), "b": float(b_ls),
                      "loss": loss(float(w_ls), float(b_ls))},
    "curvature_w": curv_w,
    "lr_stability_limit": lr_max,
    "lr_demo": {str(lr): run(lr, 12) for lr in (0.001, 0.01, 0.03)},
}
(GEN / "deep_gd_steps.json").write_text(json.dumps(out, indent=1))
print("start loss", loss(0, 0))
for r in steps:
    print(f"step {r['step']}: w={r['w']:.4f} b={r['b']:.4f} loss={r['loss']:.4f} "
          f"dL/dw={r['dw']:.4f} dL/db={r['db']:.4f}")
print("least squares w,b,loss:", w_ls, b_ls, loss(float(w_ls), float(b_ls)))
print("curvature in w:", curv_w, "stability limit:", lr_max)

# ---- loss surface with descent path -------------------------------------
ws = np.linspace(-0.05, 0.75, 220)
bs = np.linspace(-0.9, 1.1, 220)
WW, BB = np.meshgrid(ws, bs)
L = np.zeros_like(WW)
for i in range(WW.shape[0]):
    for j in range(WW.shape[1]):
        L[i, j] = loss(WW[i, j], BB[i, j])

long_path = run(LR, 60)
fig, ax = plt.subplots(figsize=(5.4, 3.8))
cs = ax.contour(WW, BB, L, levels=np.geomspace(0.02, 8, 14), colors=OK["sky"],
                linewidths=0.8)
ax.plot([r["w"] for r in long_path], [r["b"] for r in long_path], "-",
        color=OK["vermillion"], lw=1.2, zorder=3)
ax.plot([r["w"] for r in steps], [r["b"] for r in steps], "o",
        color=OK["vermillion"], ms=5, zorder=4)
for r in steps:
    ax.annotate(str(r["step"]), (r["w"], r["b"]), textcoords="offset points",
                xytext=(5, -10), fontsize=8)
ax.plot([w_ls], [b_ls], "*", color=OK["blue"], ms=14, zorder=5)
ax.annotate("least squares\nsolution", (w_ls, b_ls), textcoords="offset points",
            xytext=(-62, 12), fontsize=8)
ax.set_xlabel("slope $w$")
ax.set_ylabel("intercept $b$")
ax.set_title(f"MSE surface and the first steps (learning rate {LR})")
save_svg(fig, "deep_gd_surface")

# ---- three learning rates ------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), sharey=False)
for ax, lr, label in zip(axes, (0.001, 0.01, 0.03),
                         ("too small", "about right", "diverging")):
    rows = out["lr_demo"][str(lr)]
    ls = [r["loss"] for r in rows]
    ax.plot(range(len(ls)), ls, "-o", ms=3, color=OK["vermillion"])
    ax.set_yscale("log")
    ax.set_title(f"lr = {lr}\n{label}")
    ax.set_xlabel("step")
axes[0].set_ylabel("MSE loss (log scale)")
save_svg(fig, "deep_gd_learning_rates")
for lr in (0.001, 0.01, 0.03):
    rows = out["lr_demo"][str(lr)]
    print(f"lr={lr}: loss after 12 steps = {rows[-1]['loss']:.4g}")
