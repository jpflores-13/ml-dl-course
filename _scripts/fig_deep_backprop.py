"""Forward and backward pass through a 2-2-1 network, every number printed.

Teaching example: one candidate enhancer, two features (best CTCF PWM score in
bits, GC fraction), label "accessible" = 1. Two hidden ReLU units, one sigmoid
output, binary cross-entropy loss. The backward pass is checked against a
central finite difference, which is the point of the page: it is derivatives.

Also computes how the gradient shrinks with depth for sigmoid versus ReLU
hidden layers (the vanishing gradient figure).

Outputs:
  _generated/deep_backprop.json
  _generated/deep_vanishing_gradients.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, save_svg
import matplotlib.pyplot as plt

x = np.array([2.0, 0.5])          # PWM score (bits), GC fraction
y = 1.0                            # accessible

W1 = np.array([[0.50, -0.40],
               [0.30, 0.80]])      # rows = hidden units
b1 = np.array([0.10, -0.20])
W2 = np.array([0.70, -0.60])
b2 = 0.05


def forward(W1, b1, W2, b2, x):
    z1 = W1 @ x + b1
    a1 = np.maximum(z1, 0.0)
    z2 = float(W2 @ a1 + b2)
    p = 1.0 / (1.0 + np.exp(-z2))
    return z1, a1, z2, p


def bce(p, y):
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)))


z1, a1, z2, p = forward(W1, b1, W2, b2, x)
L = bce(p, y)

# backward pass
dz2 = p - y                                   # dL/dz2 for sigmoid + BCE
dW2 = dz2 * a1
db2 = dz2
da1 = dz2 * W2
dz1 = da1 * (z1 > 0).astype(float)
dW1 = np.outer(dz1, x)
db1 = dz1

# finite-difference check on every parameter
eps = 1e-6


def loss_with(params):
    W1_, b1_, W2_, b2_ = params
    return bce(forward(W1_, b1_, W2_, b2_, x)[3], y)


num = {}
for name, arr in (("W1", W1), ("b1", b1), ("W2", W2)):
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        up, dn = arr.copy(), arr.copy()
        up[i] += eps
        dn[i] -= eps
        pr = {"W1": W1, "b1": b1, "W2": W2}
        a = [up if k == name else v for k, v in pr.items()] + [b2]
        b = [dn if k == name else v for k, v in pr.items()] + [b2]
        g[i] = (loss_with(a) - loss_with(b)) / (2 * eps)
        it.iternext()
    num[name] = g
num["b2"] = np.array((loss_with([W1, b1, W2, b2 + eps])
                      - loss_with([W1, b1, W2, b2 - eps])) / (2 * eps))

lr = 0.5
W2n = W2 - lr * dW2
b2n = b2 - lr * db2
W1n = W1 - lr * dW1
b1n = b1 - lr * db1
p_new = forward(W1n, b1n, W2n, b2n, x)[3]
L_new = bce(p_new, y)

print("z1 =", z1, " a1 =", a1, " z2 =", z2, " p =", p, " loss =", L)
print("dz2 =", dz2, "dW2 =", dW2, "db2 =", db2)
print("da1 =", da1, "dz1 =", dz1)
print("dW1 =\n", dW1, "\ndb1 =", db1)
print("finite difference dW1 =\n", num["W1"])
print("max |analytic - numeric| =",
      max(np.abs(dW1 - num["W1"]).max(), np.abs(dW2 - num["W2"]).max(),
          np.abs(db1 - num["b1"]).max(), abs(db2 - float(num["b2"]))))
print(f"after one step at lr={lr}: p {p:.4f} -> {p_new:.4f}, loss {L:.4f} -> {L_new:.4f}")

# ---- vanishing gradients -------------------------------------------------
# A chain of single-unit layers, weight 1.0 at each layer, input 0.5.
# Track |dL/dz| as it is carried back through each layer.
depths = np.arange(1, 21)


def chain(act, w=1.0, x0=0.5):
    """Return |gradient| reaching the input after passing back through d layers."""
    out = []
    a = x0
    g = 1.0
    acts = []
    for _ in range(depths[-1]):
        z = w * a
        if act == "sigmoid":
            a = 1.0 / (1.0 + np.exp(-z))
            d = a * (1 - a)
        else:
            a = max(z, 0.0)
            d = 1.0 if z > 0 else 0.0
        acts.append(d * w)
    for d in depths:
        out.append(abs(np.prod(acts[:d])))
    return np.array(out)


g_sig = chain("sigmoid")
g_relu = chain("relu")
for d in (1, 5, 10, 20):
    print(f"depth {d:2d}: sigmoid chain |grad| = {g_sig[d-1]:.3e}, "
          f"ReLU chain |grad| = {g_relu[d-1]:.3e}")

fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.semilogy(depths, g_sig, "-o", ms=4, color=OK["vermillion"], label="sigmoid units")
ax.semilogy(depths, g_relu, "-s", ms=4, color=OK["blue"], label="ReLU units")
ax.set_xlabel("layers the gradient is carried back through")
ax.set_ylabel("size of the gradient (log scale)")
ax.set_xticks([1, 5, 10, 15, 20])
ax.legend(frameon=False)
ax.set_title("What depth does to the gradient")
save_svg(fig, "deep_vanishing_gradients")

json.dump({
    "x": x.tolist(), "y": y,
    "W1": W1.tolist(), "b1": b1.tolist(), "W2": W2.tolist(), "b2": b2,
    "forward": {"z1": z1.tolist(), "a1": a1.tolist(), "z2": z2, "p": p, "loss": L},
    "backward": {"dz2": dz2, "dW2": dW2.tolist(), "db2": db2,
                 "da1": da1.tolist(), "dz1": dz1.tolist(),
                 "dW1": dW1.tolist(), "db1": db1.tolist()},
    "finite_difference": {k: np.asarray(v).tolist() for k, v in num.items()},
    "one_step": {"lr": lr, "p_new": p_new, "loss_new": L_new},
    "vanishing": {"depths": depths.tolist(),
                  "sigmoid": g_sig.tolist(), "relu": g_relu.tolist()},
}, open(GEN / "deep_backprop.json", "w"), indent=1)
