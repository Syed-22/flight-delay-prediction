# Report prose

The report should read as though a competent engineer wrote it about work they
actually did. Plain technical English, past tense, declarative.

## Banned vocabulary

These words make technical writing sound generated. None of them appear in the
report:

> leverage, robust, cutting-edge, state-of-the-art, delve, seamless, harness,
> unlock, powerful, comprehensive, holistic, synergy, paradigm, revolutionary,
> game-changing, elevate, streamline, facilitate, utilize, myriad, plethora,
> navigate (figuratively), landscape (figuratively), realm, tapestry,
> testament to, it is worth noting that, it should be noted that

Say "used" not "utilized", "we removed" not "we leveraged the removal of",
"strong" not "robust", "wide" not "comprehensive".

## Banned constructions

**The three-item flourish.** "Fast, accurate, and reliable." Say the one thing
that is true and load-bearing.

**The empty contrast.** "It's not just about accuracy - it's about
understanding." Delete.

**Hedge stacking.** "This may potentially suggest that there could be some
indication." Either it does or it might. Choose.

**Restating the heading.** A section called Regression does not open with "In
this section, we perform regression."

**Dashes.** No em dashes and no en dashes anywhere, in prose, captions,
tables or comments. In LaTeX that means no `---` and no `--`. Use a comma, a
colon, or a full stop; write ranges as `January to October` and `12:00 to
20:00`. Single hyphens in compound words and in `\cmidrule` specs are fine.
An empty table cell is `n/a`, never a dash.

**Congratulating the work.** No "notably", "impressively", "remarkably". Report
the number; the reader decides whether it is impressive.

## What good sentences look like

> The classifier reached a PR-AUC of 0.412 on the 2017 test set, against a base
> rate of 0.187.

Not:

> The model demonstrated remarkably robust performance, achieving a
> comprehensive PR-AUC of 0.412 which highlights its powerful predictive
> capabilities.

---

> Weather at the destination was taken as of the scheduled departure hour rather
> than the scheduled arrival hour. The source data records observed conditions,
> not forecasts, so arrival-hour weather would not have been available at the
> time of prediction.

Not:

> To ensure a robust and leakage-free pipeline, we carefully leveraged a
> comprehensive temporal alignment strategy.

## Numbers

- Three decimal places for AUC, precision, recall, F1.
- One decimal place for minutes.
- Percentages as percentages: "18.7% of flights", not "0.187 of flights", except
  inside a metrics table where the column is defined as a proportion.
- Always give the comparison. A PR-AUC of 0.412 is meaningless without the 0.187
  base rate beside it.
- Never report a metric without saying which split produced it.

## Honesty

State limitations in the body where they arise, not quarantined in a closing
paragraph nobody reads.

Three belong in this report:

1. Weather is observed rather than forecast, so the destination snapshot stands
   in for the forecast a working system would use. The two are not directly
   comparable - a forecast covers the right hour but carries its own error - and
   the swap was not tested, so the numbers describe the setup as built.
2. Cancelled and diverted flights were dropped, so the model says nothing about
   cancellation - arguably the outcome passengers care most about.
3. The pre-departure model is substantially weaker than the post-departure
   comparison. That is the correct result, and the report explains why rather
   than apologising for it.

Do not describe a modest result as strong. A pre-departure ROC-AUC near 0.72 on
this problem is a reasonable outcome for a genuinely hard forecasting task, and
saying exactly that is more credible than inflating it.

## Structure

One idea per paragraph, three to six sentences. If a paragraph needs a bulleted
list of parallel facts, it probably wants a table.

Every figure gets a sentence in the body saying what it shows and why it
matters. A figure nobody discusses gets cut.

Define an acronym once, at first use. Do not re-explain it.

## Length

Fifteen to twenty pages including figures. If a section runs long, the excess is
usually method narration - what was tried and abandoned - which belongs in the
notebooks, not the report.
