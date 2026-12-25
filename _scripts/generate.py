#!/usr/bin/env python3
"""Pre-render step: fetch the reference matrices and run the figure scripts.

Quarto runs this before every project render (`pre-render` in _quarto.yml).
It does three things, in this order:

1. **Fetch and cache the motif matrices the guide uses**, from JASPAR
   (`https://jaspar.elixir.no/api/v1/matrix/<id>/?format=json`) into
   `_generated/jaspar/<id>.json`. A matrix already on disk is never fetched
   again. Pages and figure scripts read it from there, so the guide builds
   with no network.

2. **Run every computation script** a page needs: anything matching
   `_scripts/fig_*.py` or `_scripts/fig_*.R`. Each one runs with the project
   root as its working directory and writes into `_generated/`. A script is
   re-run only when its own text, its interpreter or the cached matrices
   change (a SHA-256 of all three, kept in `_generated/manifest.json`).

3. **Collect the numbers** the pages quote. A script that wants a number in
   the prose writes them as a JSON object in `_generated/<name>.json` (the
   same stem as the script, by convention); `_generated/values/<name>.json`
   works too. This step merges every such file into `_generated/values.json`,
   which the `{{< val >}}` shortcode reads. Each file becomes one group, named
   after its stem, so two scripts can both use a key called "teaching" without
   colliding and a page's path is predictable: `<stem>.<key>.<key>`.
   Non-finite numbers (NaN, Infinity) are written as null and logged, because
   one of them anywhere makes the whole file unreadable to the shortcode.

Nothing here can fail a render. Every step catches its own errors, logs them
with a `[generate]` prefix and carries on; a step that worked before keeps its
earlier output.

Outputs (all committed, so CI and a fresh clone render without the network):
  _generated/jaspar/<id>.json   the raw JASPAR record
  _generated/<anything>         whatever the figure scripts write
  _generated/values/<stem>.json one script's numbers
  _generated/values.json        all of them merged, read by {{< val >}}
  _generated/manifest.json      per script: hash, exit code, seconds, outputs

Environment variables:
  GUIDE_SKIP_GENERATE=1   do nothing at all; render the committed outputs.
                          CI sets this (.github/workflows/publish.yml).
  GUIDE_FORCE_GENERATE=1  ignore the cache and re-run every script.
  GUIDE_ONLY=a,b          run only these scripts (by file stem, e.g. fig_pwm).
  GUIDE_NO_FETCH=1        never reach the network; use the cached matrices.
  GUIDE_TIMEOUT=600       seconds allowed per script.
  GUIDE_RSCRIPT=/path/Rscript   where to find Rscript, if not on PATH.
  GUIDE_PYTHON=/path/python     the interpreter for fig_*.py (default: this one).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "1"  # bump to invalidate every cached script output

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "_scripts"
OUT = ROOT / "_generated"
JASPAR_DIR = OUT / "jaspar"
VALUES_DIR = OUT / "values"
VALUES = OUT / "values.json"
MANIFEST = OUT / "manifest.json"

TIMEOUT = int(os.environ.get("GUIDE_TIMEOUT", "600"))
JASPAR_API = "https://jaspar.elixir.no/api/v1/matrix/{id}/?format=json"

# Matrices the guide is built on. Add an ID here when a page needs one; the
# fetch is cached, so adding one costs a single request, once.
JASPAR_MATRICES = [
    "MA0139.1",   # CTCF, Homo sapiens, C2H2 zinc finger: the running example
]


def log(msg: str) -> None:
    print(f"[generate] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# 1. JASPAR matrices
# ---------------------------------------------------------------------------

def fetch_matrix(matrix_id: str) -> bool:
    """Cache one JASPAR record. True if it is on disk when this returns."""
    target = JASPAR_DIR / f"{matrix_id}.json"
    if target.exists() and target.stat().st_size > 0:
        return True
    if os.environ.get("GUIDE_NO_FETCH") == "1":
        log(f"{matrix_id}: not cached and GUIDE_NO_FETCH=1; skipping")
        return False

    url = JASPAR_API.format(id=matrix_id)
    log(f"{matrix_id}: fetching {url}")
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        log(f"{matrix_id}: fetch failed ({e}); the pages that need it will say so")
        return False

    try:
        record = json.loads(raw)
    except json.JSONDecodeError as e:
        log(f"{matrix_id}: the reply was not JSON ({e})")
        return False
    if not isinstance(record, dict) or "pfm" not in record:
        log(f"{matrix_id}: the reply has no 'pfm' field; not saving it")
        return False

    JASPAR_DIR.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"{matrix_id}: saved to _generated/jaspar/{target.name}")
    return True


def fetch_all_matrices() -> list[Path]:
    have = []
    for matrix_id in JASPAR_MATRICES:
        try:
            if fetch_matrix(matrix_id):
                have.append(JASPAR_DIR / f"{matrix_id}.json")
        except Exception as e:  # never break the render
            log(f"{matrix_id}: unexpected error: {e!r}")
    return have


# ---------------------------------------------------------------------------
# 2. Figure and computation scripts
# ---------------------------------------------------------------------------

def find_tool(name: str, override_env: str, extra: list[str]) -> str | None:
    override = os.environ.get(override_env)
    if override and os.access(override, os.X_OK):
        return override
    hit = shutil.which(name)
    if hit:
        return hit
    for cand in extra:
        if os.access(cand, os.X_OK):
            return cand
    return None


PYTHON = os.environ.get("GUIDE_PYTHON") or sys.executable
RSCRIPT = find_tool("Rscript", "GUIDE_RSCRIPT", [
    "/opt/mamba/envs/guide/bin/Rscript",
    "/opt/guide-env/bin/Rscript",
    "/usr/local/bin/Rscript",
])


def script_tasks() -> list[dict]:
    tasks = []
    for path in sorted(SCRIPTS.glob("fig_*")):
        if path.suffix.lower() == ".py":
            runner = [PYTHON, str(path)]
        elif path.suffix.upper() == ".R":
            if not RSCRIPT:
                log(f"{path.name}: Rscript not found (set GUIDE_RSCRIPT); "
                    f"keeping the committed output")
                continue
            runner = [RSCRIPT, "--vanilla", str(path)]
        else:
            continue
        tasks.append({"name": path.stem, "file": path, "cmd": runner})
    return tasks


def task_hash(task: dict, matrix_files: list[Path]) -> str:
    h = hashlib.sha256()
    h.update(f"{VERSION}\0{task['name']}\0".encode())
    h.update(b"\0".join(Path(p).name.encode() for p in task["cmd"]))
    h.update(b"\0")
    try:
        h.update(task["file"].read_bytes())
    except OSError:
        pass
    # a change to a cached matrix invalidates every script, which is cheap and
    # stops the prose and the figures from disagreeing
    for m in sorted(matrix_files):
        try:
            h.update(m.name.encode())
            h.update(m.read_bytes())
        except OSError:
            pass
    return h.hexdigest()


def run_env() -> dict:
    env = dict(os.environ)
    env.setdefault("LC_ALL", "C.UTF-8")
    env["TERM"] = "dumb"
    env["NO_COLOR"] = "1"
    env["MPLBACKEND"] = "Agg"          # no display in CI or in this container
    env["GUIDE_ROOT"] = str(ROOT)
    env["GUIDE_GENERATED"] = str(OUT)
    env["GUIDE_JASPAR"] = str(JASPAR_DIR)
    env["GUIDE_VALUES"] = str(VALUES_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def outputs_of(before: dict[str, float]) -> list[str]:
    """Files under _generated/ that a script just wrote or changed."""
    after = snapshot()
    changed = [p for p, mtime in after.items()
               if p not in before or before[p] != mtime]
    return sorted(changed)


def snapshot() -> dict[str, float]:
    out = {}
    for dirpath, dirnames, filenames in os.walk(OUT):
        dirnames[:] = sorted(d for d in dirnames if d not in {"jaspar"})
        for fn in filenames:
            if fn in {"manifest.json", "values.json"}:
                continue
            fp = Path(dirpath) / fn
            try:
                out[fp.relative_to(OUT).as_posix()] = fp.stat().st_mtime_ns
            except OSError:
                pass
    return out


def run_task(task: dict) -> dict | None:
    before = snapshot()
    t0 = time.time()
    try:
        r = subprocess.run(task["cmd"], cwd=ROOT, env=run_env(),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=TIMEOUT)
        rc, output = r.returncode, r.stdout or ""
    except subprocess.TimeoutExpired:
        rc, output = 124, f"timed out after {TIMEOUT} s"
    except OSError as e:
        rc, output = 127, str(e)
    return {
        "returncode": rc,
        "seconds": round(time.time() - t0, 1),
        "output": output,
        "files": outputs_of(before),
    }


# ---------------------------------------------------------------------------
# 3. Merge the numbers the pages quote
# ---------------------------------------------------------------------------

RESERVED_VALUE_NAMES = {"manifest", "values"}


def finite_only(node, path: str, bad: list[str]):
    """Replace NaN and +/-Infinity with null, recording where they were.

    Python's json.dump writes those three as bare NaN/Infinity, which is not
    valid JSON. A single one of them anywhere makes the whole of values.json
    unreadable to the {{< val >}} shortcode, and every number on every page
    silently turns into a missing-value marker. So they are scrubbed here,
    loudly, rather than being allowed to take the site down."""
    if isinstance(node, dict):
        return {k: finite_only(v, f"{path}.{k}", bad) for k, v in node.items()}
    if isinstance(node, list):
        return [finite_only(v, f"{path}[{i}]", bad) for i, v in enumerate(node)]
    if isinstance(node, float) and not math.isfinite(node):
        bad.append(f"{path.lstrip('.')}={node}")
        return None
    return node


def group_name(path: Path) -> str:
    """The {{< val >}} group a JSON file's numbers live under: its file stem.

    Dots become underscores, because the shortcode splits a path on dots
    (MA0139.1.json -> MA0139_1). Hyphens are left alone: they are not
    separators (classical-pca-values.auroc works)."""
    return path.stem.replace(".", "_")


def merge_values() -> int:
    """Every JSON file a script wrote -> _generated/values.json, one group each.

    A script's numbers live under its output file's stem, so two scripts can
    both use a key called "teaching" without colliding, and the path a page
    writes is predictable from the file name:

        _generated/foundations_eval.json  {"auroc": 0.92}
        {{< val foundations_eval.auroc >}}

    Files under _generated/jaspar/ (raw API records) and the two files this
    script owns (manifest.json, values.json) are left out."""
    merged: dict = {}
    sources: list[Path] = sorted(OUT.glob("*.json")) + sorted(VALUES_DIR.glob("*.json"))
    for path in sources:
        if path.resolve() in {VALUES.resolve(), MANIFEST.resolve()}:
            continue
        name = group_name(path)
        if name in RESERVED_VALUE_NAMES:
            log(f"{path.name}: {name!r} is a reserved group name; left out")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            log(f"{path.name}: not usable JSON ({e}); left out of values.json")
            continue
        if not isinstance(data, dict):
            log(f"{path.name}: the top level must be an object; left out of values.json")
            continue
        if "pfm" in data and "matrix_id" in data:
            # a copy of a raw JASPAR record, not a page's numbers: too big to put
            # in front of every page, and the figure script reads it from disk
            continue
        bad: list[str] = []
        data = finite_only(data, "", bad)
        if bad:
            log(f"{path.name}: {len(bad)} non-finite number(s) written as null "
                f"(first: {bad[0]}); the script should not emit NaN or Infinity")
        if name in merged:
            log(f"{path.name}: group {name!r} is already filled; this file wins")
        merged[name] = data

    try:
        VALUES.write_text(
            json.dumps(merged, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
    except (OSError, ValueError) as e:
        log(f"cannot write _generated/values.json: {e}")
        return 0
    size = VALUES.stat().st_size
    if size > 1_000_000:
        log(f"values.json is {size // 1024} kB; every page loads it, so keep the "
            f"big arrays in a figure's own file instead")
    return len(merged)


# ---------------------------------------------------------------------------

def main() -> int:
    if os.environ.get("GUIDE_SKIP_GENERATE") == "1":
        log("GUIDE_SKIP_GENERATE=1: rendering the committed outputs in _generated/")
        return 0

    OUT.mkdir(exist_ok=True)
    VALUES_DIR.mkdir(parents=True, exist_ok=True)

    matrix_files = fetch_all_matrices()

    try:
        manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    except (OSError, json.JSONDecodeError):
        manifest = {}

    force = os.environ.get("GUIDE_FORCE_GENERATE") == "1"
    only = {n for n in os.environ.get("GUIDE_ONLY", "").split(",") if n}

    tasks = script_tasks()
    if not tasks:
        log("no fig_*.py or fig_*.R scripts in _scripts/ yet")

    ran = cached = failed = 0
    for task in tasks:
        name = task["name"]
        if only and name not in only:
            continue
        digest = task_hash(task, matrix_files)
        old = manifest.get(name, {})
        have = [f for f in old.get("files", []) if (OUT / f).exists()]

        # a helper module (fig_*_common.py) writes nothing of its own; cache it
        # on its hash alone, or it would re-run on every render
        if not force and old.get("hash") == digest and (have or not old.get("files")):
            cached += 1
            continue
        if not force and old.get("failed_hash") == digest:
            failed += 1  # failed last time with the same input; logged then
            continue

        log(f"{name}: {' '.join(Path(c).name for c in task['cmd'])}")
        try:
            result = run_task(task)
        except Exception as e:  # never break the render
            log(f"{name}: unexpected error: {e!r}")
            failed += 1
            continue

        if result["returncode"] != 0:
            failed += 1
            tail = (result["output"].strip().splitlines() or [""])[-1][:200]
            log(f"{name}: exit code {result['returncode']} "
                f"({result['seconds']} s): {tail}")
            if have:
                log(f"{name}: keeping the earlier output")
            manifest[name] = {
                **old,
                "returncode": result["returncode"],
                "failed_hash": digest,
            }
            continue

        manifest[name] = {
            "script": task["file"].relative_to(ROOT).as_posix(),
            "returncode": 0,
            "seconds": result["seconds"],
            "files": result["files"],
            "hash": digest,
        }
        if not result["files"]:
            log(f"{name}: ran cleanly but wrote nothing under _generated/")
        ran += 1

    # a script that is gone keeps its files; the integrator removes them by hand
    live = {t["name"] for t in tasks}
    if not only:
        for name in sorted(set(manifest) - live):
            log(f"{name}: no script by that name any more "
                f"(its files are left in _generated/)")
            manifest[name]["stale"] = True
    for name in live & set(manifest):
        manifest[name].pop("stale", None)

    try:
        MANIFEST.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")
    except OSError as e:
        log(f"cannot write _generated/manifest.json: {e}")

    n_values = merge_values()
    log(f"done: {ran} run, {cached} cached, {failed} with problems; "
        f"{n_values} value group(s) in values.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # never fail the render
        log(f"stopped early: {e!r}")
        sys.exit(0)
