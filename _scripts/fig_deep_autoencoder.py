"""A linear autoencoder lands on the same subspace as PCA.

Teaching example (fixed seed, labeled as such on the page): 200 cells, 8 genes,
built from two latent programs plus noise. We fit a two-unit linear autoencoder
by gradient descent and compare it with the top two principal components: the
reconstruction error and the subspace itself.

Outputs:
  _generated/deep_autoencoder.json
  _generated/deep_autoencoder_pca.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, save_svg
import matplotlib.pyplot as plt

rng = np.random.default_rng(99)
N, G, K = 200, 8, 2
prog = rng.normal(0, 1, (K, G))            # two expression programs
load = rng.normal(0, 1, (N, K))            # how much of each program per cell
X = load @ prog + rng.normal(0, 0.3, (N, G))
X = X - X.mean(axis=0, keepdims=True)

# ---- PCA via SVD ---------------------------------------------------------
U, S, Vt = np.linalg.svd(X, full_matrices=False)
Vk = Vt[:K]                                 # top-K right singular vectors
X_pca = (X @ Vk.T) @ Vk
mse_pca = float(np.mean((X - X_pca) ** 2))
var_explained = float(np.sum(S[:K] ** 2) / np.sum(S ** 2))

# ---- linear autoencoder --------------------------------------------------
W_enc = rng.normal(0, 0.1, (G, K))
W_dec = rng.normal(0, 0.1, (K, G))
lr, epochs = 0.02, 4000
hist = []
for ep in range(epochs):
    Z = X @ W_enc
    Xh = Z @ W_dec
    R = Xh - X
    gdec = Z.T @ R * (2.0 / (N * G))
    genc = X.T @ (R @ W_dec.T) * (2.0 / (N * G))
    W_dec -= lr * gdec
    W_enc -= lr * genc
    if ep % 50 == 0 or ep == epochs - 1:
        hist.append((ep, float(np.mean(R ** 2))))
Z = X @ W_enc
Xh = Z @ W_dec
mse_ae = float(np.mean((Xh - X) ** 2))

# principal angles between the autoencoder decoder rows and the PCA subspace
q_ae = np.linalg.qr(W_dec.T)[0]
q_pca = np.linalg.qr(Vk.T)[0]
sv = np.linalg.svd(q_ae.T @ q_pca, compute_uv=False)
angles = np.degrees(np.arccos(np.clip(sv, -1, 1)))

print(f"teaching matrix: {N} cells x {G} genes, built from {K} programs")
print(f"PCA ({K} components): reconstruction MSE {mse_pca:.6f}, "
      f"variance explained {100*var_explained:.2f}%")
print(f"linear autoencoder (bottleneck {K}, {epochs} steps): MSE {mse_ae:.6f}")
print(f"difference: {abs(mse_ae - mse_pca):.2e}")
print("principal angles between the two subspaces (degrees):", np.round(angles, 4))
print("singular values of X:", np.round(S, 3))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.2))
ax1.plot([h[0] for h in hist], [h[1] for h in hist], color=OK["vermillion"],
         label="autoencoder")
ax1.axhline(mse_pca, color=OK["blue"], ls="--", lw=1.0,
            label=f"PCA with {K} components")
ax1.set_xlabel("gradient step")
ax1.set_ylabel("reconstruction MSE")
ax1.set_title("It converges to the PCA error")
ax1.legend(frameon=False, fontsize=8)
pcs = X @ Vk.T
ax2.scatter(pcs[:, 0], pcs[:, 1], s=9, color=OK["blue"], label="PCA coordinates")
# align the autoencoder code to the PCA coordinates for display only
Aalign = np.linalg.lstsq(Z, pcs, rcond=None)[0]
Zal = Z @ Aalign
ax2.scatter(Zal[:, 0], Zal[:, 1], s=9, marker="x", color=OK["vermillion"],
            label="autoencoder code\n(rotated to match)")
ax2.set_xlabel("component 1")
ax2.set_ylabel("component 2")
ax2.set_title("Same two-dimensional picture")
ax2.legend(frameon=False, fontsize=8)
save_svg(fig, "deep_autoencoder_pca")

json.dump({
    "n_cells": N, "n_genes": G, "bottleneck": K, "epochs": epochs, "lr": lr,
    "mse_pca": mse_pca, "mse_autoencoder": mse_ae,
    "abs_difference": abs(mse_ae - mse_pca),
    "variance_explained": var_explained,
    "principal_angles_deg": angles.tolist(),
    "singular_values": S.tolist(),
}, open(GEN / "deep_autoencoder.json", "w"), indent=1)
