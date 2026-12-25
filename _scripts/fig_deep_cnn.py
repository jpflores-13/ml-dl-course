"""The PWM scan as a convolution, and a filter learned instead of counted.

Part A. A four-position teaching PWM (built by hand from ten invented aligned
GATA sites, labeled as a teaching example on the page) is slid along a 12-bp
one-hot sequence. Every window score, the ReLU output and the max-pooled value
are printed so the page can show the whole table.

Part B. The same shape of filter, learned by gradient descent instead of
counted from known sites. Positives are background sequences with the GATA core
planted at a random position; negatives are background only. Both are drawn
from a fixed seed and are a teaching example, not data. We then compare the
learned filter with the counted one.

Outputs:
  _generated/deep_conv_worked.json
  _generated/deep_conv_scan.svg
  _generated/deep_learned_filter.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, SENTINEL, save_svg
import matplotlib.pyplot as plt

ALPHA = "ACGT"
IDX = {c: i for i, c in enumerate(ALPHA)}


def one_hot(seq):
    m = np.zeros((4, len(seq)))
    for j, c in enumerate(seq):
        m[IDX[c], j] = 1.0
    return m


# ---- Part A: counted filter ---------------------------------------------
SITES = ["GATA", "GATA", "GATA", "GATA", "GATA",
         "GATA", "AATA", "GATC", "GTTA", "GATA"]
W = len(SITES[0])
pfm = np.zeros((4, W))
for s in SITES:
    for j, c in enumerate(s):
        pfm[IDX[c], j] += 1
PSEUDO = 0.25
ppm = (pfm + PSEUDO) / (len(SITES) + 4 * PSEUDO)
BG = 0.25
pwm = np.log2(ppm / BG)
ic_per_pos = (2.0 + np.sum(np.where(ppm > 0, ppm * np.log2(ppm), 0.0), axis=0))
total_ic = float(ic_per_pos.sum())

SEQ = "CTGGATACCAGT"
oh = one_hot(SEQ)
n_windows = len(SEQ) - W + 1
scores, windows = [], []
for i in range(n_windows):
    win = oh[:, i:i + W]
    s = float(np.sum(pwm * win))
    scores.append(s)
    windows.append(SEQ[i:i + W])
scores = np.array(scores)
relu = np.maximum(scores, 0.0)
best = int(np.argmax(scores))

POOL = 3
pooled = [float(np.max(relu[i:i + POOL])) for i in range(0, n_windows - n_windows % POOL, POOL)]

print("PFM =\n", pfm)
print("PPM =\n", np.round(ppm, 4))
print("PWM (bits) =\n", np.round(pwm, 4))
print("per-position IC:", np.round(ic_per_pos, 3), "total", round(total_ic, 3))
print(f"sequence {SEQ}, filter width {W}, {n_windows} windows")
for i, (wd, s) in enumerate(zip(windows, scores), start=1):
    print(f"  window {i:2d} ({wd}): {s:+.4f}  relu {max(s,0):.4f}")
print("best window:", best + 1, windows[best], round(scores[best], 4))
print("max over the whole feature map:", round(float(relu.max()), 4))
print(f"max pooling with width {POOL}:", [round(v, 4) for v in pooled])
print("consensus score (GATA):", round(float(np.sum(pwm * one_hot('GATA'))), 4))

# ---- Part A figure: the scan --------------------------------------------
fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(6.6, 3.6),
                               gridspec_kw={"height_ratios": [1, 1.6]})
ax0.set_xlim(-0.5, len(SEQ) - 0.5)
ax0.set_ylim(0, 1)
ax0.axis("off")
for j, c in enumerate(SEQ):
    ax0.text(j, 0.45, c, ha="center", va="center", family="monospace", fontsize=12)
ax0.add_patch(plt.Rectangle((best - 0.45, 0.12), W - 0.1, 0.68, fill=False,
                            edgecolor=OK["vermillion"], lw=1.6))
ax0.text(len(SEQ) / 2 - 0.5, 0.95, "sequence", ha="center", fontsize=9)
cols = [OK["vermillion"] if i == best else OK["blue"] for i in range(n_windows)]
ax1.bar(np.arange(n_windows) + (W - 1) / 2, scores, color=cols, width=0.7)
ax1.axhline(0, color=SENTINEL, lw=0.8)
ax1.set_xlim(-0.5, len(SEQ) - 0.5)
ax1.set_xticks(range(len(SEQ)))
ax1.set_xticklabels([str(i + 1) for i in range(len(SEQ))], fontsize=7)
ax1.set_xlabel("position in the sequence")
ax1.set_ylabel("filter score (bits)")
save_svg(fig, "deep_conv_scan")

# ---- Part B: learned filter ---------------------------------------------
rng = np.random.default_rng(20250101)
CORE = "GATA"
L = 24
N = 600


def background(n, length):
    return ["".join(ALPHA[k] for k in rng.integers(0, 4, length)) for _ in range(n)]


def plant(seq, core):
    pos = int(rng.integers(0, len(seq) - len(core) + 1))
    return seq[:pos] + core + seq[pos + len(core):]


pos_seqs = [plant(s, CORE) for s in background(N // 2, L)]
neg_seqs = background(N // 2, L)
seqs = pos_seqs + neg_seqs
labels = np.array([1.0] * (N // 2) + [0.0] * (N // 2))
X = np.stack([one_hot(s) for s in seqs])          # (N, 4, L)
order = rng.permutation(N)
X, labels, seqs = X[order], labels[order], [seqs[i] for i in order]
n_train = 400
Xtr, ytr, Xva, yva = X[:n_train], labels[:n_train], X[n_train:], labels[n_train:]

f = rng.normal(0, 0.1, (4, W))
b = 0.0
v, c = 1.0, 0.0
lr = 1.0
N_EPOCH = 400
n_win = L - W + 1
hist = []


def fwd(Xb, f, b, v, c):
    sc = np.stack([np.einsum("nij,ij->n", Xb[:, :, i:i + W], f) + b
                   for i in range(n_win)], axis=1)
    h = sc
    k = np.argmax(h, axis=1)
    m = h[np.arange(len(Xb)), k]
    z = v * m + c
    p = 1 / (1 + np.exp(-z))
    return sc, h, k, m, p


def bce(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


for epoch in range(N_EPOCH):
    sc, h, k, m, p = fwd(Xtr, f, b, v, c)
    dz = (p - ytr) / len(ytr)
    dv = float(np.sum(dz * m))
    dc = float(np.sum(dz))
    dm = dz * v
    dsc = dm
    df = np.zeros_like(f)
    for n in range(len(Xtr)):
        df += dsc[n] * Xtr[n][:, k[n]:k[n] + W]
    db = float(np.sum(dsc))
    f -= lr * df
    b -= lr * db
    v -= lr * dv
    c -= lr * dc
    tr = bce(p, ytr)
    va = bce(fwd(Xva, f, b, v, c)[4], yva)
    hist.append((epoch, tr, va))

_, _, _, _, p_va = fwd(Xva, f, b, v, c)
acc = float(np.mean((p_va > 0.5) == (yva > 0.5)))
learned_consensus = "".join(ALPHA[i] for i in np.argmax(f, axis=0))
fc = f - f.mean(axis=0, keepdims=True)
pc = pwm - pwm.mean(axis=0, keepdims=True)
corr = float(np.corrcoef(fc.ravel(), pc.ravel())[0, 1])
print("\nlearned filter (centered per column):\n", np.round(fc, 3))
print("learned consensus:", learned_consensus, " counted consensus:",
      "".join(ALPHA[i] for i in np.argmax(pwm, axis=0)))
print("correlation between learned and counted filter:", round(corr, 4))
print("held-out accuracy:", round(acc, 4), "final train/val loss:",
      round(hist[-1][1], 4), round(hist[-1][2], 4))

fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.6, 2.9))
for i, nt in enumerate(ALPHA):
    axa.plot(range(1, W + 1), fc[i], "-o", ms=4, label=nt,
             color=[OK["green"], OK["blue"], OK["orange"], OK["vermillion"]][i])
axa.axhline(0, color=SENTINEL, lw=0.7)
axa.set_xticks(range(1, W + 1))
axa.set_xlabel("filter position")
axa.set_ylabel("learned weight")
axa.set_title("the filter after training")
axa.legend(frameon=False, fontsize=8, ncol=4, loc="upper center")
e, tr_l, va_l = zip(*hist)
axb.plot(e, tr_l, color=OK["blue"], label="training")
axb.plot(e, va_l, color=OK["vermillion"], label="validation")
axb.set_xlabel("pass through the training set")
axb.set_ylabel("cross-entropy loss")
axb.set_title("while it was learning")
axb.legend(frameon=False, fontsize=8)
save_svg(fig, "deep_learned_filter")

json.dump({
    "sites": SITES, "pseudocount": PSEUDO,
    "pfm": pfm.tolist(), "ppm": ppm.tolist(), "pwm": pwm.tolist(),
    "ic_per_position": ic_per_pos.tolist(), "total_ic": total_ic,
    "sequence": SEQ, "filter_width": W, "n_windows": n_windows,
    "windows": windows, "scores": scores.tolist(), "relu": relu.tolist(),
    "best_window": best + 1, "pool_width": POOL, "pooled": pooled,
    "consensus_score": float(np.sum(pwm * one_hot("GATA"))),
    "learned": {"filter_centered": fc.tolist(), "consensus": learned_consensus,
                "correlation_with_counted": corr, "held_out_accuracy": acc,
                "n_train": n_train, "n_val": int(N - n_train), "seq_len": L,
                "epochs": len(hist), "lr": lr,
                "final_train_loss": hist[-1][1], "final_val_loss": hist[-1][2]},
}, open(GEN / "deep_conv_worked.json", "w"), indent=1)
