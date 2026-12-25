"""Overfitting, early stopping, dropout and seeds, computed on a small example.

Teaching example (fixed seed, labeled as such on the page): 24-bp background
sequences, half with a GATA core planted at a random position. The model is a
small fully connected network on the flattened one-hot sequence, trained with
plain gradient descent. The training set is deliberately tiny so the model can
memorize it.

Outputs:
  _generated/deep_training_curves.json
  _generated/deep_training_curves.svg
  _generated/deep_seed_spread.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, SENTINEL, save_svg
import matplotlib.pyplot as plt

ALPHA = "ACGT"
IDX = {c: i for i, c in enumerate(ALPHA)}
CORE = "GATA"
L = 24
N_TRAIN = 80
PLANT_AT = (8, 12, 16)
N_VAL = 400
H = 32
EPOCHS = 600
LR = 0.5


def one_hot_flat(seq):
    m = np.zeros((4, len(seq)))
    for j, c in enumerate(seq):
        m[IDX[c], j] = 1.0
    return m.reshape(-1)


def make_data(rng, n):
    seqs, y = [], []
    for i in range(n):
        s = "".join(ALPHA[k] for k in rng.integers(0, 4, L))
        if i % 2 == 0:
            p = int(rng.choice(PLANT_AT))
            s = s[:p] + CORE + s[p + len(CORE):]
            y.append(1.0)
        else:
            y.append(0.0)
        seqs.append(s)
    X = np.stack([one_hot_flat(s) for s in seqs])
    return X, np.array(y)


def bce(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def train(seed, dropout=0.0, epochs=EPOCHS, n_train=N_TRAIN):
    rng = np.random.default_rng(seed)
    Xtr, ytr = make_data(rng, n_train)
    Xva, yva = make_data(rng, N_VAL)
    d = Xtr.shape[1]
    W1 = rng.normal(0, np.sqrt(2.0 / d), (d, H))   # He initialization
    b1 = np.zeros(H)
    W2 = rng.normal(0, np.sqrt(2.0 / H), H)
    b2 = 0.0
    hist = []
    for ep in range(epochs):
        z1 = Xtr @ W1 + b1
        a1 = np.maximum(z1, 0)
        if dropout > 0:
            mask = (rng.random(a1.shape) > dropout) / (1 - dropout)
            a1d = a1 * mask
        else:
            a1d = a1
        z2 = a1d @ W2 + b2
        p = 1 / (1 + np.exp(-z2))
        dz2 = (p - ytr) / len(ytr)
        dW2 = a1d.T @ dz2
        db2 = float(dz2.sum())
        da1 = np.outer(dz2, W2)
        if dropout > 0:
            da1 = da1 * mask
        dz1 = da1 * (z1 > 0)
        dW1 = Xtr.T @ dz1
        db1 = dz1.sum(axis=0)
        W1 -= LR * dW1
        b1 -= LR * db1
        W2 -= LR * dW2
        b2 -= LR * db2
        # evaluate without dropout
        ptr = 1 / (1 + np.exp(-(np.maximum(Xtr @ W1 + b1, 0) @ W2 + b2)))
        pva = 1 / (1 + np.exp(-(np.maximum(Xva @ W1 + b1, 0) @ W2 + b2)))
        hist.append((ep, bce(ptr, ytr), bce(pva, yva),
                     float(np.mean((ptr > 0.5) == (ytr > 0.5))),
                     float(np.mean((pva > 0.5) == (yva > 0.5)))))
    return hist


SEED = 7
h = train(SEED)
ep, tr, va, tra, vaa = map(np.array, zip(*h))
best = int(np.argmin(va))
print(f"training set {N_TRAIN} sequences, validation set {N_VAL}, "
      f"hidden units {H}, parameters {4*L*H + H + H + 1}")
print(f"epoch {best}: lowest validation loss {va[best]:.4f} "
      f"(training loss there {tr[best]:.4f}, validation accuracy {vaa[best]:.3f})")
print(f"epoch {EPOCHS-1}: training loss {tr[-1]:.4f}, validation loss {va[-1]:.4f}, "
      f"training accuracy {tra[-1]:.3f}, validation accuracy {vaa[-1]:.3f}")
print(f"validation loss rose by {va[-1]-va[best]:.4f} "
      f"({100*(va[-1]-va[best])/va[best]:.0f}%) past the best epoch")

hd = train(SEED, dropout=0.5)
epd, trd, vad, trad, vaad = map(np.array, zip(*hd))
bestd = int(np.argmin(vad))
print(f"with dropout 0.5: lowest validation loss {vad[bestd]:.4f} at epoch {bestd}, "
      f"final validation loss {vad[-1]:.4f}, final validation accuracy {vaad[-1]:.3f}")

# ---- seeds ---------------------------------------------------------------
seeds = list(range(1, 11))
finals = []
for s in seeds:
    hh = train(s, epochs=200)
    finals.append(hh[-1][4])
finals = np.array(finals)
print("\nten seeds, validation accuracy after 200 epochs:",
      np.round(finals, 4).tolist())
print(f"mean {finals.mean():.4f}, sd {finals.std(ddof=1):.4f}, "
      f"range {finals.min():.4f} to {finals.max():.4f} "
      f"(spread {100*(finals.max()-finals.min()):.1f} points)")
rep = train(SEED, epochs=200)[-1][4]
rep2 = train(SEED, epochs=200)[-1][4]
print("same seed twice:", rep, rep2, "identical:", rep == rep2)

# ---- figures -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.1))
ax1.plot(ep, tr, color=OK["blue"], label="training loss")
ax1.plot(ep, va, color=OK["vermillion"], label="validation loss")
ax1.axvline(best, color=SENTINEL, lw=0.8, ls="--")
ax1.annotate(f"stop here\n(epoch {best})", (best, va[best]),
             textcoords="offset points", xytext=(16, 24), fontsize=8)
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy loss")
ax1.set_title(f"{N_TRAIN} training sequences, no regularization")
ax1.legend(frameon=False, fontsize=8)
ax2.plot(epd, trd, color=OK["blue"], label="training loss")
ax2.plot(epd, vad, color=OK["vermillion"], label="validation loss")
ax2.set_xlabel("epoch")
ax2.set_title("the same run with dropout 0.5")
ax2.legend(frameon=False, fontsize=8)
ymax = max(va.max(), vad.max(), 1.2)
for a in (ax1, ax2):
    a.set_ylim(0, ymax)
save_svg(fig, "deep_training_curves")

fig, ax = plt.subplots(figsize=(5.0, 2.8))
ax.plot(seeds, finals, "o", ms=6, color=OK["purple"])
ax.axhline(finals.mean(), color=SENTINEL, lw=0.8, ls="--")
ax.set_xticks(seeds)
ax.set_xlabel("random seed")
ax.set_ylabel("validation accuracy")
ax.set_title("Same code, same data, ten seeds")
save_svg(fig, "deep_seed_spread")

json.dump({
    "n_train": N_TRAIN, "n_val": N_VAL, "hidden": H, "epochs": EPOCHS,
    "lr": LR, "seed": SEED,
    "n_parameters": 4 * L * H + H + H + 1,
    "curve": {"epoch": ep.tolist(), "train_loss": tr.tolist(),
              "val_loss": va.tolist(), "train_acc": tra.tolist(),
              "val_acc": vaa.tolist()},
    "best_epoch": best, "best_val_loss": float(va[best]),
    "train_loss_at_best": float(tr[best]), "val_acc_at_best": float(vaa[best]),
    "final": {"train_loss": float(tr[-1]), "val_loss": float(va[-1]),
              "train_acc": float(tra[-1]), "val_acc": float(vaa[-1])},
    "dropout": {"rate": 0.5, "best_epoch": bestd,
                "best_val_loss": float(vad[bestd]),
                "final_val_loss": float(vad[-1]),
                "final_val_acc": float(vaad[-1])},
    "seeds": {"seeds": seeds, "val_acc": finals.tolist(),
              "mean": float(finals.mean()), "sd": float(finals.std(ddof=1)),
              "min": float(finals.min()), "max": float(finals.max())},
}, open(GEN / "deep_training_curves.json", "w"), indent=1)
