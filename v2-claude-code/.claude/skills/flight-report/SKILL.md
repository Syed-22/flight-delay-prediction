---
name: flight-report
description: Build the LaTeX project report for the flight arrival-delay project - an Overleaf-ready tree of main.tex, numbered section files, figures and tables, with every number read from the saved run metrics rather than retyped. Produces report/. Use when writing, regenerating or revising the written report, or after re-running any notebook whose results the report cites.
---

# The project report

Read `flight-project` first. Produces an Overleaf-ready tree in `report/`,
compiled by the user - **do not attempt to run `pdflatex`.**

```
report/                     delivered, nothing else in here
  main.tex                  self-contained: every section and table inlined
  figures/                  the six PNGs
report_src/sections/        editable source; flatten regenerates main.tex from it
```

Write the sections into `report_src/sections/`; the preamble and abstract live
in `assets/flatten.py`, which is the only place they are defined. Follow
`references/style_guide.md` for prose. Section numbering is left entirely to
LaTeX - never hardcode a number in a heading, so numbering cannot drift as
content moves.

## Numbers come from disk

Read `runs/*/metrics.json` through `collect_runs()` and generate the results
tables from that frame. **Never retype a metric into LaTeX by hand.** A re-run
of any notebook must be reflected by regenerating the tables, not by hunting
through prose for stale figures.

If a run the report cites is missing, say so and stop. Do not invent a
placeholder number, and do not leave a `TODO` that could survive into a
submitted document.

Every figure the report includes must already exist in `figures/`. The report
skill does not create figures; Modules 1 to 3 own them.

## Structure

**Keep it lean.** Eight numbered sections, six figures, four tables, **12 to 14 pages, 15 at the outside**.
The project holds 23 reported runs and 17 figures; most exist to support two or
three findings and do not belong in the document. Use `\section` and
`\subsection` only - deeper nesting means the material wants to be a table.

| # | Section | Content |
|---|---|---|
| 1 | Introduction | Problem, objective, why the prediction is made before pushback |
| 2 | Data and Preprocessing | Both sources, scope, volumes, the four weather joins, the time-zone gate, what was dropped |
| 3 | Feature Engineering and Leakage Control | The information boundary, stated explicitly |
| 4 | Exploratory Analysis | Two figures, one paragraph each |
| 5 | Classification | Models, threshold, results |
| 6 | Regression | Target transform, results, why the model scores poorly |
| 7 | Two-Stage Engine | Chaining, operating point, conditional against end-to-end |
| 8 | Results and Discussion | The regime comparison, the split gap, limitations, conclusion |

Appendix: one table mapping notebooks to outputs. **No code listings.**

## Figures - exactly six

| Figure | Section | Why it earns its place |
|---|---|---|
| `eda_06_delay_rate_by_weather` | 4 | Justifies the weather merge; carries the Simpson's-paradox finding |
| `eda_07_delay_distribution` | 4 | The tail that motivates the log target |
| `clf_01_pr_curve` | 5 | Classifier performance against the base rate |
| `clf_03_feature_importance` | 5 | Weather takes five of the top six - the project's headline |
| `reg_01_pred_vs_actual` | 6 | The flat prediction band; the regression limit made visible |
| `two_02_threshold_tradeoff` | 7 | The operating point, and why MAE is degenerate here |

Include them at `width=0.78\linewidth`, not full width. At full width the six figures alone ran the document three pages over budget.

Copy only these six into `report/figures/`. The other eleven stay in the project
and are not referenced. Use `\includegraphics[width=\linewidth]`; the files are
already 200 dpi and sized for a single column, so do not scale them. Every figure
needs a caption saying what it shows and a sentence in the body saying what it
means.

## Tables - exactly four

`booktabs` rules only, no vertical rules. Three decimal places for scores, one
for minutes. Bold the winner in each.

- **T1, section 5 - Classification.** Five models as rows, the two splits as
  column groups. Consumes ten runs.
- **T2, section 6 - Regression.** Four models as rows, the two splits as column
  groups, plus a naive-median baseline row. Consumes eight runs. Column order
  MAE, median AE, within-15, then RMSE and R squared, matching the notebook.
- **T3, section 7 - Two-stage engine.** Whole-population comparison, five rows:
  two-stage at the engine threshold, at the F1 threshold, at the MAE-optimal
  threshold, single-stage, and predict-zero.
- **T4, section 8 - Pre-departure against post-departure.** Two rows,
  classification and regression, each showing the primary metric under both
  regimes and the gap. This is one of the project's main supporting comparisons
  and gets a table of its own rather than being buried in prose. It consumes the
  four post-departure runs, so every one of the 23 reported runs is either a
  table cell or a cited number.

## Section 8 carries the argument

Two comparisons do the work.

**The regime comparison (T4).** Roughly 0.686 ROC-AUC pre-departure against
0.959 with the departure observables admitted, and MAE 37.4 minutes against 9.3.
Name the six columns that change: actual departure time, departure delay in
signed and non-negative form, the fifteen-minute departure indicator, taxi-out
and wheels-off, plus weather taken at the actual departure hour rather than the
scheduled one. Six columns, not one, and the wording should say so. State that
they shift the results further than any other choice tested, which is measured
and sufficient; do not claim they outweigh every other feature combined.
Present the gap as evidence the boundary was enforced, not as a shortfall.

**The split gap.** The random split reports PR-AUC 0.511 where the temporal split
reports 0.396 - a 29% relative inflation, large enough that a decision tree under
the random split outscores XGBoost under the temporal one. Choice of split
matters more here than choice of model. Say so.

Section 3 states the rule that makes the regime comparison meaningful: a feature
is admissible only if knowable at scheduled pushback. Work through the three
families that fail it - the outcome and its re-encodings, quantities measured en
route or after landing, and the BTS delay-cause columns whose non-nullity is the
label itself - and note that the guard is mechanical, in code, not a matter of
care.

Also in section 8: weather is observed rather than forecast, so the numbers
describe the setup as built; cancelled and diverted flights are outside scope;
and the regression is weak, with the notebook-04 diagnostic showing that rescaling is not the missing
ingredient while the features most likely to help were deliberately excluded and
never tried. State that honestly - do not present the limit as inherent to the
problem.


## Output shape - one self-contained file

`report_src/sections/*.tex` are the editable source, but **the delivered
`report/main.tex` is flattened**: every section and table inlined.
Regenerate it after editing any section.

The reason is a failure seen in practice: a modular tree compiled locally but
failed on upload because only `main.tex` reached the server, and every
`\input{sections/...}` then aborted the build. A single file plus the figures
cannot fail that way.

Set `\graphicspath{{figures/}{./}}` so the images resolve whether they land in a
subfolder or beside the file.

## Front matter

Title and author only. No institution, course or date, no table of contents, and
no page break before the first section: the document opens with the abstract.
Set `\date{}` to suppress the automatic date. If the author is not supplied,
use a visible `AUTHOR NAME` placeholder, never an invented name.

**Do not wrap placeholders in square brackets.** `\author{[NAME] \\ [INSTITUTION]}` does not
compile: after a `\\` line break LaTeX reads `[...]` as an optional length
argument and fails with "Illegal unit of measure" and "Missing number,
treated as zero", reported against the `\maketitle` line rather than
the author line. Use bare capitals - `AUTHOR NAME`, `INSTITUTION`,
`COURSE`, `DATE`.

**No references.** The report carries no bibliography and no citations. Do not
add a `thebibliography` block or a `refs.bib`.

Include an abstract of 150-200 words. Open with the problem, not with a phrase
like "This report describes": state what makes the task hard, then what was
built, the headline numbers, and the conclusion. Write it last.

## Check it before handing it over

There may be no LaTeX toolchain available, in which case a trial build is not
possible and static checks stand in for one. Verify at minimum:

- every environment balanced by name, and `document` present exactly once
- no `\\` followed by a bracket that is not a real length
- `$` count even
- unescaped `_`, `#`, `&` in running text, ignoring citation keys, labels, file
  names and `\texttt` arguments, which legitimately contain them
- a digit followed by a bare `%`, which silently comments out the rest of a line
- every `\ref` resolves to a `\label`
- every `\includegraphics` target exists on disk
- no tabular row with more cells than the column specification allows
- no doubled hyphens anywhere, which is how em and en dashes are written


## Acceptance

Complete when `report/main.tex` inputs eight section files plus the appendix,
`report/figures/` holds exactly six PNGs, every cited number traces to a
`metrics.json`, every referenced figure exists, no placeholder
numbers remain, section numbering is entirely LaTeX-generated, and the prose
passes `references/style_guide.md`.
