"""Shared plotting helpers for the Part 3 (deep learning) figures.

Figures are written as SVG with a transparent background. All axis lines,
ticks and text are drawn in the sentinel color #010101, which is rewritten to
`currentColor` on the way out so the figure inverts with the site theme.
Series colors are Okabe-Ito.
"""
from pathlib import Path
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "_generated"
GEN.mkdir(exist_ok=True)

SENTINEL = "#010101"

# Okabe-Ito
OK = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
}

plt.rcParams.update({
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
    "savefig.transparent": True,
    "text.color": SENTINEL,
    "axes.labelcolor": SENTINEL,
    "axes.edgecolor": SENTINEL,
    "xtick.color": SENTINEL,
    "ytick.color": SENTINEL,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
})


def save_svg(fig, name):
    """Save `fig` to _generated/<name>.svg with theme-following ink."""
    path = GEN / f"{name}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = path.read_text()
    svg = re.sub(SENTINEL, "currentColor", svg, flags=re.IGNORECASE)
    svg = svg.replace("#010101", "currentColor")
    path.write_text(svg)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def fmt(x, nd=4):
    return f"{x:.{nd}f}"
