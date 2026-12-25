#!/usr/bin/env python3
"""Shared SVG drawing helpers for the Part 2 (classical/) data figures.

Every figure is written as hand-rolled SVG rather than exported from a plotting
library, for one reason: the stroke and text colors have to follow the page
theme. Axes, ticks and labels use `currentColor`; data series use CSS custom
properties with an Okabe-Ito hex fallback, e.g. `var(--ok-blue, #0072B2)`.

Series colors are Okabe-Ito, which is color-blind safe. Nothing in these
figures is distinguished by color alone: every series also gets a marker shape
or a direct label.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATED = ROOT / "_generated"

# Okabe-Ito. Keys match the CSS custom properties the styles/ layer defines.
OKABE_ITO = {
    "ok-black": "#000000",
    "ok-orange": "#E69F00",
    "ok-skyblue": "#56B4E9",
    "ok-green": "#009E73",
    "ok-yellow": "#F0E442",
    "ok-blue": "#0072B2",
    "ok-vermillion": "#D55E00",
    "ok-purple": "#CC79A7",
}

SERIES = ["ok-blue", "ok-vermillion", "ok-green", "ok-orange",
          "ok-purple", "ok-skyblue", "ok-yellow", "ok-black"]

MARKERS = ["circle", "square", "triangle", "diamond", "cross", "circle",
           "square", "triangle"]


def color(name: str) -> str:
    """A theme-aware fill/stroke value for a named Okabe-Ito color."""
    return f"var(--{name}, {OKABE_ITO[name]})"


def series_color(i: int) -> str:
    return color(SERIES[i % len(SERIES)])


def marker(i: int) -> str:
    return MARKERS[i % len(MARKERS)]


def esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


class Fig:
    """A minimal SVG canvas with one linear-scaled data area."""

    def __init__(self, width=640, height=400, pad=(54, 16, 44, 56), title=None):
        # pad = (left, right, bottom, top)
        self.w, self.h = width, height
        self.pl, self.pr, self.pb, self.pt = pad
        self.parts: list[str] = []
        self.defs: list[str] = []
        self.title = title
        self.x0, self.x1 = 0.0, 1.0
        self.y0, self.y1 = 0.0, 1.0

    # -- scaling ---------------------------------------------------------
    def xlim(self, a, b):
        self.x0, self.x1 = float(a), float(b)
        return self

    def ylim(self, a, b):
        self.y0, self.y1 = float(a), float(b)
        return self

    @property
    def plot_w(self):
        return self.w - self.pl - self.pr

    @property
    def plot_h(self):
        return self.h - self.pt - self.pb

    def sx(self, x):
        if self.x1 == self.x0:
            return self.pl
        return self.pl + (float(x) - self.x0) / (self.x1 - self.x0) * self.plot_w

    def sy(self, y):
        if self.y1 == self.y0:
            return self.pt + self.plot_h
        return self.pt + self.plot_h - (float(y) - self.y0) / (self.y1 - self.y0) * self.plot_h

    # -- primitives ------------------------------------------------------
    def raw(self, s):
        self.parts.append(s)
        return self

    def line(self, x1, y1, x2, y2, stroke="currentColor", width=1.4, dash=None,
             opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{self.sx(x1):.2f}" y1="{self.sy(y1):.2f}" '
            f'x2="{self.sx(x2):.2f}" y2="{self.sy(y2):.2f}" stroke="{stroke}" '
            f'stroke-width="{width}"{d} opacity="{opacity}" />')
        return self

    def path(self, pts, stroke="currentColor", width=1.8, dash=None, fill="none"):
        if not pts:
            return self
        d = "M " + " L ".join(f"{self.sx(x):.2f},{self.sy(y):.2f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linejoin="round"{da} />')
        return self

    def point(self, x, y, shape="circle", fill="currentColor", r=4.0,
              stroke="none", width=1.2, opacity=1.0, px_coords=False):
        px, py = (x, y) if px_coords else (self.sx(x), self.sy(y))
        o = f' opacity="{opacity}"' if opacity != 1.0 else ""
        if shape == "circle":
            self.parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{r}" '
                              f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{o} />')
        elif shape == "square":
            s = r * 1.78
            self.parts.append(f'<rect x="{px - s / 2:.2f}" y="{py - s / 2:.2f}" '
                              f'width="{s:.2f}" height="{s:.2f}" fill="{fill}" '
                              f'stroke="{stroke}" stroke-width="{width}"{o} />')
        elif shape == "triangle":
            s = r * 1.3
            self.parts.append(
                f'<polygon points="{px:.2f},{py - s * 1.25:.2f} '
                f'{px - s * 1.1:.2f},{py + s * 0.8:.2f} {px + s * 1.1:.2f},{py + s * 0.8:.2f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{o} />')
        elif shape == "diamond":
            s = r * 1.3
            self.parts.append(
                f'<polygon points="{px:.2f},{py - s:.2f} {px + s:.2f},{py:.2f} '
                f'{px:.2f},{py + s:.2f} {px - s:.2f},{py:.2f}" fill="{fill}" '
                f'stroke="{stroke}" stroke-width="{width}"{o} />')
        elif shape == "cross":
            s = r
            self.parts.append(
                f'<path d="M {px - s:.2f},{py - s:.2f} L {px + s:.2f},{py + s:.2f} '
                f'M {px - s:.2f},{py + s:.2f} L {px + s:.2f},{py - s:.2f}" '
                f'stroke="{fill}" stroke-width="{max(width, 1.8)}" fill="none"{o} />')
        return self

    def rect(self, x, y, w, h, fill="currentColor", stroke="none", width=1.0,
             opacity=1.0, rx=0):
        px, py = self.sx(x), self.sy(y + h)
        pw = self.sx(x + w) - self.sx(x)
        ph = self.sy(y) - self.sy(y + h)
        self.parts.append(
            f'<rect x="{px:.2f}" y="{py:.2f}" width="{pw:.2f}" height="{ph:.2f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
            f'opacity="{opacity}" />')
        return self

    def text(self, x, y, s, anchor="middle", size=12, fill="currentColor",
             dy=0, weight="normal", italic=False, px=False, opacity=1.0):
        tx, ty = (x, y) if px else (self.sx(x), self.sy(y))
        st = ' font-style="italic"' if italic else ""
        self.parts.append(
            f'<text x="{tx:.2f}" y="{ty + dy:.2f}" text-anchor="{anchor}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}"'
            f'{st} opacity="{opacity}">{esc(s)}</text>')
        return self

    # -- axes ------------------------------------------------------------
    def axes(self, xticks=None, yticks=None, xlabel=None, ylabel=None,
             xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:g}", grid=True,
             zero_lines=False):
        L, R = self.pl, self.pl + self.plot_w
        T, B = self.pt, self.pt + self.plot_h
        if grid and yticks:
            for t in yticks:
                y = self.sy(t)
                self.parts.append(
                    f'<line x1="{L}" y1="{y:.2f}" x2="{R}" y2="{y:.2f}" '
                    f'stroke="currentColor" stroke-width="0.6" opacity="0.18" />')
        if zero_lines:
            if self.x0 <= 0 <= self.x1:
                self.parts.append(
                    f'<line x1="{self.sx(0):.2f}" y1="{T}" x2="{self.sx(0):.2f}" '
                    f'y2="{B}" stroke="currentColor" stroke-width="0.8" opacity="0.35" />')
            if self.y0 <= 0 <= self.y1:
                self.parts.append(
                    f'<line x1="{L}" y1="{self.sy(0):.2f}" x2="{R}" '
                    f'y2="{self.sy(0):.2f}" stroke="currentColor" stroke-width="0.8" opacity="0.35" />')
        self.parts.append(f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" '
                          f'stroke="currentColor" stroke-width="1.2" />')
        self.parts.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{B}" '
                          f'stroke="currentColor" stroke-width="1.2" />')
        for t in (xticks or []):
            x = self.sx(t)
            self.parts.append(f'<line x1="{x:.2f}" y1="{B}" x2="{x:.2f}" '
                              f'y2="{B + 4}" stroke="currentColor" stroke-width="1" />')
            self.text(x, B + 17, xfmt(t), size=11, px=True)
        for t in (yticks or []):
            y = self.sy(t)
            self.parts.append(f'<line x1="{L - 4}" y1="{y:.2f}" x2="{L}" '
                              f'y2="{y:.2f}" stroke="currentColor" stroke-width="1" />')
            self.text(L - 8, y + 4, yfmt(t), anchor="end", size=11, px=True)
        if xlabel:
            self.text((L + R) / 2, self.h - 8, xlabel, size=12.5, px=True)
        if ylabel:
            self.parts.append(
                f'<text x="14" y="{(T + B) / 2:.2f}" text-anchor="middle" '
                f'font-size="12.5" fill="currentColor" '
                f'transform="rotate(-90 14 {(T + B) / 2:.2f})">{esc(ylabel)}</text>')
        return self

    def legend(self, entries, x=None, y=None, size=11.5):
        """entries: list of (label, color, shape|None)."""
        lx = x if x is not None else self.pl + 12
        ly = y if y is not None else self.pt + 14
        for i, (label, col, shape) in enumerate(entries):
            yy = ly + i * 17
            if shape:
                self.point(lx, yy - 4, shape=shape, fill=col, r=4.2,
                           px_coords=True)
            else:
                self.parts.append(f'<rect x="{lx - 5}" y="{yy - 9}" width="10" '
                                  f'height="10" fill="{col}" />')
            self.text(lx + 11, yy, label, anchor="start", size=size, px=True)
        return self

    def render(self, alt: str) -> str:
        defs = "\n".join(self.defs)
        body = "\n".join(self.parts)
        t = f'<title>{esc(alt)}</title>' if alt else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'width="100%" role="img" aria-label="{esc(alt)}" '
                f'font-family="system-ui, sans-serif">\n{t}\n'
                f'<defs>{defs}</defs>\n{body}\n</svg>\n')

    def save(self, name: str, alt: str):
        GENERATED.mkdir(exist_ok=True)
        out = GENERATED / name
        out.write_text(self.render(alt))
        print(f"wrote {out.relative_to(ROOT)}")
        return out


def write_values(name: str, values: dict):
    """Numbers a page quotes in prose, written next to the figure that shows them."""
    GENERATED.mkdir(exist_ok=True)
    out = GENERATED / name
    out.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")
    return out


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        if raw <= mag * mult:
            step = mag * mult
            break
    else:
        step = mag * 10
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + step * 1e-9:
        out.append(round(v, 10))
        v += step
    return out
