"""Receptive field arithmetic for plain and dilated convolution stacks.

Three computations:
  A. a small plain stack (used on the CNN page) layer by layer;
  B. how far a plain stack of width-3 layers reaches, versus one where the
     dilation doubles (used on the dilated convolution page);
  C. Basenji's seven dilated layers over 128-bp bins, to check the ~32 kb
     receptive field reported in the paper.

Outputs:
  _generated/deep_receptive_field.json
  _generated/deep_receptive_field.svg
"""
import json
import numpy as np
from fig_deep_common import GEN, OK, save_svg
import matplotlib.pyplot as plt


def stack(layers):
    """layers: list of (name, kernel, stride, dilation). Returns per-layer rows."""
    r, j = 1, 1
    rows = []
    for name, k, s, d in layers:
        r = r + (k - 1) * j * d
        j = j * s
        rows.append({"layer": name, "kernel": k, "stride": s, "dilation": d,
                     "jump": j, "receptive_field": r})
    return rows


# ---- A. a small plain stack ---------------------------------------------
plain_small = stack([
    ("conv 1 (width 8)", 8, 1, 1),
    ("max pool 4", 4, 4, 1),
    ("conv 2 (width 8)", 8, 1, 1),
    ("max pool 4", 4, 4, 1),
    ("conv 3 (width 8)", 8, 1, 1),
])
print("A. plain stack")
for row in plain_small:
    print(f"  {row['layer']:<18} jump {row['jump']:>4}  receptive field "
          f"{row['receptive_field']:>6} bp")

# ---- B. plain versus dilated --------------------------------------------
K = 3
n_layers = np.arange(1, 13)
plain_rf = [stack([("c", K, 1, 1)] * int(n))[-1]["receptive_field"] for n in n_layers]
dil_rf = [stack([("c", K, 1, 2 ** i) for i in range(int(n))])[-1]["receptive_field"]
          for n in n_layers]
print("\nB. width-3 layers, plain versus doubling dilation")
for n, a, b in zip(n_layers, plain_rf, dil_rf):
    print(f"  {n:2d} layers: plain {a:>5} bp, dilated {b:>6} bp")

TARGET = 100_000
layers_needed_plain = (TARGET - 1) // (K - 1)
# dilated: 1 + 2*(2^n - 1) = 2^(n+1) - 1 >= TARGET
layers_needed_dil = int(np.ceil(np.log2((TARGET + 1) / 2)))
print(f"  to cover {TARGET:,} bp: plain needs {layers_needed_plain:,} layers, "
      f"dilated needs {layers_needed_dil}")

# ---- C. Basenji's dilated tower -----------------------------------------
BIN = 128
basenji = stack([("dilated conv %d" % (i + 1), 3, 1, 2 ** i) for i in range(7)])
basenji_bp = [{**r, "receptive_field_bp": r["receptive_field"] * BIN}
              for r in basenji]
print("\nC. seven dilated width-3 layers over 128-bp bins")
for r in basenji_bp:
    print(f"  {r['layer']:<16} dilation {r['dilation']:>3}  "
          f"{r['receptive_field']:>4} bins = {r['receptive_field_bp']:>7,} bp")

fig, ax = plt.subplots(figsize=(5.4, 3.3))
ax.semilogy(n_layers, plain_rf, "-o", ms=4, color=OK["blue"],
            label="plain width-3 layers")
ax.semilogy(n_layers, dil_rf, "-s", ms=4, color=OK["vermillion"],
            label="dilation doubling each layer")
ax.axhline(TARGET, color=OK["green"], lw=1.0, ls="--")
ax.text(1, TARGET * 1.3, "100 kb", color=OK["green"], fontsize=8)
ax.set_xlabel("number of layers")
ax.set_ylabel("receptive field (bp, log scale)")
ax.set_xticks(n_layers[::2])
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("How far back along the sequence a unit can see")
save_svg(fig, "deep_receptive_field")

json.dump({
    "plain_small": plain_small,
    "kernel": K,
    "n_layers": n_layers.tolist(),
    "plain_rf": plain_rf, "dilated_rf": dil_rf,
    "target_bp": TARGET,
    "layers_needed_plain": int(layers_needed_plain),
    "layers_needed_dilated": layers_needed_dil,
    "basenji": basenji_bp, "bin_bp": BIN,
    "basenji_total_bp": basenji_bp[-1]["receptive_field_bp"],
}, open(GEN / "deep_receptive_field.json", "w"), indent=1)
