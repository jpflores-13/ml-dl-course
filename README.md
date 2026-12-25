# An illustrated guide to machine learning and deep learning in genomics

Source of <https://jpflores-13.github.io/ml-dl-course>: a guide for genomics
labs to the models that appear in their literature. One idea per page, built
from nothing, with a worked example in genomics terms and one figure per
concept.

Text is CC BY 4.0 (`LICENSE`), code is MIT (`LICENSE-code`).
Author: JP Flores.

## Build the site

You need [Quarto](https://quarto.org) 1.11 or later. To re-run the figure
scripts you also need Python 3.11+ and R; `envs/guide.yml` has both.

```bash
git clone https://github.com/jpflores-13/ml-dl-course.git
cd ml-dl-course
conda env create -f envs/guide.yml      # only to rebuild figures
conda activate ml-dl-guide

quarto preview                               # live preview, re-renders on save
quarto render                                # full build into _site/
quarto render foundations/04-pwm.qmd         # one page
GUIDE_SKIP_GENERATE=1 quarto render          # skip the pre-render step
```

Render a single page as `quarto render path/to/page.qmd`, with no `--to`.
Adding `--to html` replaces the project's whole `format: html` block, so the
page comes out with Quarto's default theme: no palette, no `.fig-svg` styles and
no dark mode. If a figure looks unstyled, that is almost always why.

`quarto render` runs `_scripts/generate.py` first (see below). The site goes to
`_site/`, which is not committed: GitHub Actions builds and publishes it on
every push to `main` (`.github/workflows/publish.yml`). That workflow needs
*Settings > Pages > Source: "GitHub Actions"* set once in the repository.

The project is a Quarto **website**, not a book, so `render:` uses globs: a
part that is half written still renders, and a single page renders on its own.
Page numbering lives in each page's `subtitle` (`Foundations 4`), not in
Quarto's section numbering.

## The two things every page author needs

### 1. A computed number in the text: `{{< val >}}`

No number is typed into the prose by hand. A script computes it, writes it to
JSON under `_generated/`, and the page pulls it in, so the text and the figure
beside it can never disagree.

**Write the number from a script.** Put the numbers your page quotes into a
JSON object and save it as `_generated/<name>.json`. The file name is the group
the numbers live under, so give it the same stem as your script:

```python
# _scripts/fig_foundations_pwm.py
import json, os, pathlib
out = pathlib.Path(os.environ.get("GUIDE_GENERATED", "_generated"))
json.dump(
    {"teaching": {"width": 6, "ic_total": 6.47, "consensus": "TGACGT"},
     "ctcf": {"width": 19, "ic_total": 17.15}},
    (out / "foundations_pwm_numbers.json").open("w"), indent=1,
)
```

```r
# _scripts/fig_foundations_motifs.R
out <- Sys.getenv("GUIDE_GENERATED", "_generated")
jsonlite::write_json(
  list(ctcf = list(width = 19L, ic_total = 17.15)),
  file.path(out, "foundations_motifs.json"),
  auto_unbox = TRUE, digits = 6
)
```

**Use the number in the page.** `generate.py` merges every such file into
`_generated/values.json` and the `val` shortcode reads it by dotted path:
`<file stem>.<key>.<key>`.

```markdown
The matrix is {{< val foundations_pwm_numbers.teaching.width unit="bp" >}} wide
and carries {{< val foundations_pwm_numbers.teaching.ic_total unit="bits" >}}
of information. Its consensus is
{{< val foundations_pwm_numbers.teaching.consensus >}}.

ENCODE called {{< val reading_negatives.n_peaks >}} peaks genome-wide.
```

| Form | Renders |
|:--|:--|
| `{{< val foundations_eval.auroc >}}` | `0.92` (two decimals by default) |
| `{{< val foundations_eval.auroc fmt="%.3f" >}}` | `0.922` |
| `{{< val foundations_eval.n_neg >}}` | `10,000` (separators above 9999) |
| `{{< val foundations_eval.n_neg comma="false" >}}` | `10000` |
| `{{< val ctcf.width unit="bp" >}}` | `19 bp` (non-breaking thin space) |
| `{{< val ctcf.consensus >}}` | `TGGCCACCAGGGGGCGCTA` as inline code |
| `{{< val some.label code="false" >}}` | forces plain text instead of code |
| `{{< val name="ctcf.width" >}}` | same as the positional form |

Rules worth knowing:

- Integers print with no decimal point; other numbers get two decimals unless
  you pass `fmt=`. A string that looks like a sequence, a file name or a JASPAR
  ID is set as inline code; `code="true"` / `code="false"` overrides that.
- **Hyphens in a group name are fine** (`classical-pca-values.auroc`); only dots
  separate the path. A dot in a file stem becomes an underscore
  (`MA0139.1.json` would be `MA0139_1`, if it were a value file).
- A missing key renders a visible orange `[val? your.key]` marker **and** logs a
  render warning. A typo shows up in review instead of leaving a blank.
- `values.json` is loaded on every page, so keep large arrays (a full PFM, a
  per-file table) in the figure's own output file and put only the numbers the
  prose quotes in the value file. `generate.py` warns past 1 MB.
- Two files cannot share a group name; `generate.py` logs it if they try.
- Files under `_generated/jaspar/` and raw JASPAR records are left out of
  `values.json` on purpose.

### 2. An inline SVG figure: `.fig-svg`

Concept diagrams are hand-written SVG in the `.qmd`. No raster, no external
image service. The wrapper centers the drawing, holds it to the text column,
and makes the SVG inherit the body font and the body text color.

```markdown
::: {#fig-pwm-scan .fig-svg}
<svg viewBox="0 0 520 150" role="img"
     aria-label="A six-position window sits over a twelve-base sequence; the window's six per-position weights are added into one score shown at the right.">
  <title>A matrix scanned along a sequence</title>
  <rect x="10" y="20" width="300" height="34" rx="4" class="fig-panel"/>
  <rect x="100" y="20" width="150" height="34" rx="4" class="fig-stroke-vermil"/>
  <text x="110" y="43" class="fig-fill-vermil">T G A C G T</text>
  <path d="M 10 80 H 310" class="fig-rule"/>
  <path d="M 175 60 V 95" class="fig-dashed"/>
  <circle cx="175" cy="105" r="6" class="fig-fill-green"/>
  <text x="20" y="130" class="fig-muted">one offset of seven</text>
</svg>

A six-position matrix scanned along a twelve-base sequence.
:::
```

- Always give a `viewBox` and no `width`/`height`; the wrapper scales it.
- Give `role="img"` and an `aria-label` that **says what the figure shows**, not
  "diagram of X". Add a `<title>` as well for hover text.
- Give the div an `#fig-` id and put the caption as the last paragraph inside
  it. Quarto then numbers it and `@fig-pwm-scan` cross-references it.
- Anything you leave unstyled inherits `currentColor`, so it inverts with the
  theme for free. Reach for a palette color only when a figure needs to tell two
  things apart, and never rely on color alone.

The palette is Okabe-Ito, available three ways: as SCSS variables (`$ok-blue`),
as CSS custom properties for the SVG (`var(--ok-blue)`), and as utility classes.
The CSS properties are redefined for dark mode in `styles/theme-dark.scss`, so a
figure written against them inverts without being touched.

| Class | What it does | Also as |
|:--|:--|:--|
| `.fig-stroke` | `currentColor` stroke, no fill | |
| `.fig-rule` | hairline in the muted rule color | `var(--fig-rule)` |
| `.fig-panel` | faint background panel | `var(--fig-panel)` |
| `.fig-muted` | muted label fill | `var(--fig-muted)` |
| `.fig-dashed` | dashed `currentColor` stroke | |
| `.fig-fill-blue` | fill in a palette color | `var(--ok-blue)` |
| `.fig-stroke-blue` | stroke in a palette color | `var(--ok-blue)` |
| `.fig-text-blue` | text fill in a palette color | `var(--ok-blue)` |

The eight color names are `black`, `orange`, `sky`, `green`, `yellow`, `blue`,
`vermil`, `purple`, for `.fig-fill-*`, `.fig-stroke-*`, `.fig-text-*` and
`var(--ok-*)`. `black` is the ink color and inverts to near-white in dark mode,
so it is the right choice for a line that should read as neutral.

Data figures (a real sequence logo, an auROC and auPRC pair, a PCA of real
counts) are different: a script in `_scripts/` writes an SVG into `_generated/`
and the page includes it as a normal image.

```markdown
![A sequence logo of JASPAR MA0139.1, nineteen positions tall at the CCCTC core
and low at both flanks.](/_generated/foundations_logo_ma0139.svg){#fig-ctcf-logo}
```

## Other page conventions the styles support

```markdown
::: {.callout-note collapse="true"}
## The math

$$ W_{b,i} = \log_2 \frac{p_{b,i}}{q_b} $$
:::
```

renders as a quiet gray aside with " — optional" after the title, so nobody
feels obliged to open it. Equations go here, never in the main flow before the
reader has seen the idea as a picture or a number. MathJax is on.

```markdown
::: {.where-this-shows-up}
## Where this shows up

- [Convolutional networks](../deep/04-cnn.qmd) use this as layer one
- [BPNet](../atlas/bpnet.qmd) reads its filters back out as motifs
:::
```

ends every page with a green-ruled cross-link block. Not a summary.

Atlas pages wrap each of the eight card sections in `::: {.card-section}`;
`.card-results`, `.card-limits` and `.card-paper` recolor the rule for "what it
got right", "what it cannot do" and "the paper". `.model-tagline` is the one-line
summary under the title, and `.lineage` styles the table on `atlas/index.qmd`.

## How `_scripts/generate.py` works

Quarto's `pre-render` step. It does three things and can never fail a render:
every step logs its own problems with a `[generate]` prefix and carries on, and
a step that worked before keeps its earlier output.

1. **Fetches the motif matrices**, from JASPAR's API into
   `_generated/jaspar/<id>.json`. A matrix already on disk is never fetched
   again. Add an ID to `JASPAR_MATRICES` in the script when a page needs one.
2. **Runs every `_scripts/fig_*.py` and `_scripts/fig_*.R`**, with the project
   root as the working directory. Each is cached on a SHA-256 of its own text,
   its interpreter and the cached matrices, so a render only re-runs what
   changed. A script that fails keeps its last good output and logs the error.
3. **Merges the value files** into `_generated/values.json` for `{{< val >}}`.

Your script is handed these in its environment:

| Variable | What |
|:--|:--|
| `GUIDE_ROOT` | the repository root |
| `GUIDE_GENERATED` | `_generated/`, where to write |
| `GUIDE_JASPAR` | `_generated/jaspar/`, where the matrices are |
| `GUIDE_VALUES` | `_generated/values/`, an alternative place for a value file |

A helper module shared by several figures can be named `fig_*_common.py`; it
writes nothing and is cached on its hash alone.

Knobs: `GUIDE_SKIP_GENERATE=1` (do nothing; CI sets this),
`GUIDE_FORCE_GENERATE=1` (ignore the cache), `GUIDE_ONLY=fig_a,fig_b`,
`GUIDE_NO_FETCH=1` (never reach the network), `GUIDE_TIMEOUT=600` (seconds per
script), `GUIDE_RSCRIPT=/path/to/Rscript`, `GUIDE_PYTHON=/path/to/python`.

**`_generated/` is committed**, so the site renders anywhere, including CI,
with no network and no R. After changing a figure script, render locally and
commit `_generated/` along with the change. `_generated/manifest.json` records
what each script produced, how long it took and the hash it was cached on.

## Folder map

```
_quarto.yml            site configuration (navbar, sidebar, formats)
index.qmd              what the guide is, the two arguments, how to read it
glossary.qmd           every term, in genomics language, linked to its page
references.qmd         every citation, grouped by part, with PMID and DOI
about.qmd              license, how to cite, how to contribute, what it does not do
foundations/           part 1: models, regression, the PWM page, evaluation
classical/             part 2: trees, kernels, PCA, clustering, HMMs, empirical Bayes
deep/                  part 3: the perceptron through attention and transfer learning
atlas/                 part 4: one page per model, eight fixed sections each
reading/               part 5: leakage, negative sets, attribution, refereeing
styles/                theme.scss (palette, figures, callouts), theme-dark.scss
_extensions/val/       the {{< val >}} shortcode (Lua)
_scripts/generate.py   pre-render: fetch matrices, run figure scripts, merge values
_scripts/fig_*.py|R    the computations behind the figures and the numbers
_generated/            committed output: figures, value files, values.json, manifest
envs/guide.yml         conda environment for rebuilding the figures
.github/workflows/     publish.yml: render and deploy to GitHub Pages
```

## Adding a page

1. Put the file where its part lives, named `NN-topic.qmd`.
2. Front matter is three fields:

   ```yaml
   ---
   title: "Position weight matrices"
   subtitle: "Foundations 4"
   description: one sentence, plain
   ---
   ```

   Quote the description if it contains a colon, or the render stops.
3. Open with a `::: {.callout-note}` headed **What you'll get out of this**,
   three or four bullets. No time estimates: this is a guide, not a workshop.
4. `##` headings are the unit of reading; keep the sections short.
5. End with **Where this shows up**, two to four links, not a summary.
6. Add it to the sidebar and, if it starts a part, the navbar in `_quarto.yml`.

## Rebuilding the environment

`envs/guide.yml` pins Python 3.12 and R 4.4 and leaves the rest on current
releases. Every package has builds for `linux-64` (also used by WSL2) and
`osx-arm64` except `bioconductor-universalmotif`, which has no `osx-arm64`
build in bioconda at all and whose newest `osx-64` build lags well behind
`linux-64`. The comment at the top of `envs/guide.yml` gives the two ways round
it on Apple silicon. Re-check this when bumping the environment, against
`https://conda.anaconda.org/<channel>/<platform>/repodata.json`.
