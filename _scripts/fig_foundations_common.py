"""Shared plotting helpers for the Part 1 (Foundations) figures.

Same convention as the Part 3 helpers: SVG with a transparent background, all
ink drawn in the sentinel color #010101, which is rewritten to `currentColor`
on the way out so a figure inverts with the site theme. Series colors are
Okabe-Ito.
"""
from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "_generated"
GEN.mkdir(exist_ok=True)

SENTINEL = "#010101"

OK = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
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
    "legend.frameon": False,
})


def save_svg(fig, name):
    path = GEN / f"{name}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = path.read_text()
    svg = re.sub(SENTINEL, "currentColor", svg, flags=re.IGNORECASE)
    path.write_text(svg)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def save_values(name, values):
    """Write the numbers a page quotes next to the figure that shows them."""
    path = GEN / f"{name}.json"
    path.write_text(json.dumps(values, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")
    return path
