"""Pretraining, feature extraction and full fine-tuning on a small target task.

Teaching example (fixed seed, labeled as such on the page). Source task: 2,000
sequences, half carrying a GATA core. Target task: 20 sequences, half carrying
the extended core GATAA. Three ways to fit the target task are compared on the
same held-out set of 400 target sequences:

  1. train from scratch;
  2. keep the pretrained hidden layer frozen and fit only the output weights;
  3. start from the pretrained weights and train everything.

Outputs:
  _generated/deep_transfer.json
  _generated/deep_transfer.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, save_svg
import matplotlib.pyplot as plt

ALPHA = "ACGT"
IDX = {c: i for i, c in enumerate(ALPHA)}
L, H, LR = 24, 32, 0.5
PLANT_AT = (8, 12, 16)


def one_hot_flat(seq):
    m = np.zeros((4, len(seq)))
    for j, c in enumerate(seq):
        m[IDX[c], j] = 1.0
    return m.reshape(-1)


def make(rng, n, core):
    X, y = [], []
    for i in range(n):
        s = "".join(ALPHA[k] for k in rng.integers(0, 4, L))
        if i % 2 == 0:
            p = int(rng.choice(PLANT_AT))
            s = s[:p] + core + s[p + len(core):]
            y.append(1.0)
        else:
            y.append(0.0)
        X.append(one_hot_flat(s))
    return np.stack(X), np.array(y)


def bce(p, t):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean(-(t * np.log(p) + (1 - t) * np.log(1 - p))))


def fit(X, y, epochs, W1, b1, W2, b2, train_hidden=True, lr=LR):
    for _ in range(epochs):
        z1 = X @ W1 + b1
        a1 = np.maximum(z1, 0)
        p = 1 / (1 + np.exp(-(a1 @ W2 + b2)))
        dz2 = (p - y) / len(y)
        dW2 = a1.T @ dz2
        db2 = float(dz2.sum())
        if train_hidden:
            da1 = np.outer(dz2, W2)
            dz1 = da1 * (z1 > 0)
            W1 = W1 - lr * (X.T @ dz1)
            b1 = b1 - lr * dz1.sum(axis=0)
        W2 = W2 - lr * dW2
        b2 = b2 - lr * db2
    return W1, b1, W2, b2


def acc(X, y, W1, b1, W2, b2):
    p = 1 / (1 + np.exp(-(np.maximum(X @ W1 + b1, 0) @ W2 + b2)))
    return float(np.mean((p > 0.5) == (y > 0.5))), bce(p, y)


rng = np.random.default_rng(2024)
d = 4 * L
Xs, ys = make(rng, 2000, "GATA")
Xt, yt = make(rng, 20, "GATAA")
Xv, yv = make(rng, 400, "GATAA")


def init(seed):
    r = np.random.default_rng(seed)
    return (r.normal(0, np.sqrt(2.0 / d), (d, H)), np.zeros(H),
            r.normal(0, np.sqrt(2.0 / H), H), 0.0)


# source model
W1s, b1s, W2s, b2s = fit(Xs, ys, 400, *init(1))
src_acc = acc(Xs, ys, W1s, b1s, W2s, b2s)
print(f"source task ({len(Xs)} sequences, GATA): accuracy {src_acc[0]:.3f}, "
      f"loss {src_acc[1]:.4f}")

results = {}
# 1. from scratch
W1a, b1a, W2a, b2a = fit(Xt, yt, 400, *init(2))
results["from scratch"] = acc(Xv, yv, W1a, b1a, W2a, b2a)
# 2. frozen features
r = np.random.default_rng(3)
W1b, b1b, W2b, b2b = fit(Xt, yt, 400, W1s.copy(), b1s.copy(),
                         r.normal(0, np.sqrt(2.0 / H), H), 0.0,
                         train_hidden=False)
results["frozen features"] = acc(Xv, yv, W1b, b1b, W2b, b2b)
# 3. full fine-tuning
r = np.random.default_rng(3)
W1c, b1c, W2c, b2c = fit(Xt, yt, 400, W1s.copy(), b1s.copy(),
                         r.normal(0, np.sqrt(2.0 / H), H), 0.0,
                         train_hidden=True, lr=LR / 5)
results["fine-tuned"] = acc(Xv, yv, W1c, b1c, W2c, b2c)
# 4. the source model used as is, no target training at all
results["source model as is"] = acc(Xv, yv, W1s, b1s, W2s, b2s)

for k, (a, l) in results.items():
    print(f"  {k:<20} held-out accuracy {a:.3f}  loss {l:.4f}")

fig, ax = plt.subplots(figsize=(5.4, 3.0))
names = list(results)
vals = [results[k][0] for k in names]
ax.barh(names[::-1], vals[::-1],
        color=[OK["blue"], OK["green"], OK["orange"], OK["vermillion"]][::-1])
for i, v in enumerate(vals[::-1]):
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0, 1.05)
ax.set_xlabel("accuracy on 400 held-out target sequences")
ax.set_title("20 labeled target sequences, four ways")
save_svg(fig, "deep_transfer")

json.dump({
    "n_source": len(Xs), "n_target": len(Xt), "n_val": len(Xv),
    "source_core": "GATA", "target_core": "GATAA",
    "hidden": H, "epochs": 400, "lr": LR, "finetune_lr": LR / 5,
    "source_accuracy": src_acc[0], "source_loss": src_acc[1],
    "results": {k: {"accuracy": v[0], "loss": v[1]} for k, v in results.items()},
}, open(GEN / "deep_transfer.json", "w"), indent=1)
