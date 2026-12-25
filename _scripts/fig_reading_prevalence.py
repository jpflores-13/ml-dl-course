#!/usr/bin/env python3
"""How rare a CTCF peak window actually is, genome-wide.

Counts the peaks in ENCODE's HCT116 CTCF IDR peak file and divides by the number
of non-overlapping 200 bp windows in the assembled part of hg38, so the class
ratio quoted on reading/02-negative-sets.qmd is computed rather than guessed.

Sources (both cached in --cache, downloaded once):
  https://www.encodeproject.org/files/ENCFF072BUT/@@download/ENCFF072BUT.bed.gz
  https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes

Writes _generated/reading_prevalence.json.

Usage: python3 fig_reading_prevalence.py [--cache DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
from pathlib import Path

PEAK_URL = "https://www.encodeproject.org/files/ENCFF072BUT/@@download/ENCFF072BUT.bed.gz"
SIZES_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes"
WINDOW = 200
PRIMARY = re.compile(r"^chr([0-9]{1,2}|X|Y)$")


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-sS", "-L", "-o", str(tmp), url], check=True)
    tmp.rename(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    default_cache = Path(os.environ.get("TMPDIR", "/tmp")) / "ml-dl-course-cache"
    ap.add_argument("--cache", type=Path, default=default_cache)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "_generated")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sizes_path = fetch(SIZES_URL, args.cache / "hg38.chrom.sizes")
    primary_bp = 0
    all_bp = 0
    n_primary = 0
    for line in sizes_path.read_text().splitlines():
        if not line.strip():
            continue
        name, length = line.split("\t")[:2]
        all_bp += int(length)
        if PRIMARY.match(name):
            primary_bp += int(length)
            n_primary += 1

    peak_path = fetch(PEAK_URL, args.cache / "ENCFF072BUT.bed.gz")
    n_peaks = 0
    n_peaks_primary = 0
    with gzip.open(peak_path, "rt") as fh:
        for line in fh:
            if not line.strip():
                continue
            n_peaks += 1
            if PRIMARY.match(line.split("\t", 1)[0]):
                n_peaks_primary += 1

    windows = primary_bp // WINDOW
    res = {
        "peak_file": "ENCFF072BUT",
        "n_peaks_total": n_peaks,
        "n_peaks_primary_chromosomes": n_peaks_primary,
        "n_primary_chromosomes": n_primary,
        "hg38_primary_bp": primary_bp,
        "hg38_primary_gb": round(primary_bp / 1e9, 2),
        "hg38_all_sequences_bp": all_bp,
        "window_bp": WINDOW,
        "n_windows": int(windows),
        "one_positive_per": int(round(windows / n_peaks_primary)),
        "prevalence": n_peaks_primary / windows,
    }
    (args.out / "reading_prevalence.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
