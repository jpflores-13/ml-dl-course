"""A worked self-attention matrix over six positions of a toy locus.

Teaching example. Six bins along a locus: a promoter, an enhancer, a CTCF site
and three bins with nothing in them. Each bin carries a three-element feature
vector. Small integer query, key and value matrices are chosen by hand so the
arithmetic can be followed; the softmax weights are computed, not asserted.

Also computes the size of the attention matrix at the resolutions real models
work at.

Outputs:
  _generated/deep_attention.json
  _generated/deep_attention_matrix.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, save_svg
import matplotlib.pyplot as plt

LABELS = ["promoter", "empty", "enhancer", "empty", "CTCF site", "empty"]
# features: [is promoter, is enhancer, is CTCF site]
X = np.array([
    [1, 0, 0],
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 0],
], dtype=float)

W_Q = np.array([[2, 0],
                [0, 1],
                [0, 1]], dtype=float)
W_K = np.array([[0, 0],
                [2, 0],
                [0, 2]], dtype=float)
W_V = np.array([[1, 0],
                [0, 3],
                [0, 1]], dtype=float)

Q = X @ W_Q
K = X @ W_K
V = X @ W_V
d_k = W_Q.shape[1]
S = Q @ K.T / np.sqrt(d_k)
A = np.exp(S - S.max(axis=1, keepdims=True))
A = A / A.sum(axis=1, keepdims=True)
O = A @ V

np.set_printoptions(precision=4, suppress=True)
print("Q =\n", Q, "\nK =\n", K, "\nV =\n", V)
print("raw scores Q K^T / sqrt(d_k), d_k =", d_k, "\n", np.round(S, 4))
print("attention weights (rows sum to 1):\n", np.round(A, 4))
print("row sums:", np.round(A.sum(axis=1), 6))
print("output = A V:\n", np.round(O, 4))
print("promoter row: weight on the enhancer =", round(float(A[0, 2]), 4),
      "weight on each empty bin =", round(float(A[0, 1]), 4),
      "weight on the CTCF site =", round(float(A[0, 4]), 4))

# ---- the quadratic cost -------------------------------------------------
cases = {
    "6 positions (this example)": 6,
    "1,536 bins of 128 bp (Enformer)": 1536,
    "196,608 positions (Enformer input, at base resolution)": 196608,
}
costs = {k: v * v for k, v in cases.items()}
for k, v in costs.items():
    print(f"  {k}: {v:,} pairs")
ratio = costs["196,608 positions (Enformer input, at base resolution)"] / \
    costs["1,536 bins of 128 bp (Enformer)"]
print("  ratio base resolution / 128-bp bins:", f"{ratio:,.0f}")

# ---- figure --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.9, 4.1))
im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(6), LABELS, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(6), LABELS, fontsize=8)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if A[i, j] > 0.5 else "#222222")
ax.set_xlabel("read from (keys)")
ax.set_ylabel("position doing the reading (queries)")
ax.set_title("Attention weights")
save_svg(fig, "deep_attention_matrix")

json.dump({
    "labels": LABELS, "X": X.tolist(),
    "W_Q": W_Q.tolist(), "W_K": W_K.tolist(), "W_V": W_V.tolist(),
    "Q": Q.tolist(), "K": K.tolist(), "V": V.tolist(), "d_k": d_k,
    "scores": S.tolist(), "attention": A.tolist(), "output": O.tolist(),
    "costs": costs, "ratio_base_vs_bins": ratio,
}, open(GEN / "deep_attention.json", "w"), indent=1)
