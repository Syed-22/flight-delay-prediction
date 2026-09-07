---
name: flight-regress
description: Train the arrival-delay regressor and assemble the two-stage prediction engine for the flight arrival-delay project - ridge baseline through tree ensembles to gradient boosting on the delayed subset, with a log1p target and metrics reported in minutes, then chain classifier and regressor and evaluate end to end. Produces notebooks 04 and 05. Use for regression, delay-minute prediction, or two-stage engine evaluation on this project.
---

# Module 3 - regression and the two-stage engine

Read `flight-project` first, and `flight-classify` for how the stage-one model
was built. Produces `notebooks/04_regression.ipynb` and
`notebooks/05_two_stage.ipynb`.

---

## 04 - regression

Predict `ArrDelayMinutes` for flights that arrive late. Trained on
`ArrDel15 == 1` only - roughly 19% of the table, about 250-280 k rows.

### Target

`log1p(ArrDelayMinutes)`, with every metric reported in **real minutes** after
`expm1`. The conditional distribution is truncated at 15 and has a tail running
past a thousand minutes; on the raw scale, squared error is dominated by a
handful of extreme delays and the model spends its capacity there. Show this
with figure `eda_07` from Module 1 rather than asserting it.

Report MAE, RMSE, R², median absolute error, and the share of predictions
**within 15 and within 30 minutes**. The last two are what a human can actually
interpret, and they belong in the headline sentence.

### Models

| Model | Why it is here |
|---|---|
| `Ridge` | Linear floor, scaled and one-hot inside a `Pipeline`. |
| `RandomForestRegressor` | |
| `ExtraTreesRegressor` | |
| `HistGradientBoostingRegressor` | **Cross-check only**, as in Module 2: trained, never reported, run id prefixed `_xcheck_`. |
| `XGBRegressor` | `tree_method="hist"`. Expected winner. |

Same discipline as Module 2: transformers fitted inside the pipeline on training
folds only, `assert_no_leakage()` called on the matrix and the admitted count
printed, `RandomizedSearchCV` with `n_jobs=-1` on the search and `n_jobs=1` on
the estimator, the test year touched once.

The historical rate features must still be fitted on the training period only,
exactly as in Module 1. The subset changed; the rule did not.

### Runs

Four reported models on the primary `pre_departure` regime under both splits,
plus the ridge baseline and the winner on `post_departure` under the temporal
split - ten reported runs, with the HistGradientBoosting cross-check alongside.
`new_run(cfg, "reg", regime, split, model)`.

**Every cache from Module 2 applies here unchanged and is mandatory**: per-run
skip on `runs/<run_id>/metrics.json`, feature matrices cached per regime and
reused rather than rebuilt, hyperparameter searches written to
`runs/_search/reg_<model>.json` and run once on `pre_departure` + temporal, and a
`FORCE` list for deliberate refits. Print the fitted/cached tally at the end. A
second execution that reports zero cached runs means the caching is broken.

Detect categoricals with `is_numeric_dtype`, never by matching dtype names, and
assert the matrix has no NaN and no constant columns before fitting.

### Expected results, and what was measured

Measured on the full data: the best pre-departure regressor reaches MAE 37.4
minutes against a naive baseline - predicting the training median of 40 minutes
for every delayed flight - of 38.2, with R squared around -0.04. This is a weak
model and the report should say so directly rather than dressing it up.

A diagnostic in notebook 04 examined where the shortfall comes from, because a
model carrying no information and a model on the wrong scale produce similar
scores:

- rank correlation between prediction and actual is about 0.21, so the ordering
  is not empty
- predictions span far less range than the outcome: sd 8.3 against 72.3, with a
  mean of 44 against 63
- a Duan smearing correction (factor about 1.42) moves R squared from -0.04 to
  +0.03 and lowers RMSE, but pushes MAE from 37.4 to 41.5 and the within-15
  share from 0.35 to 0.20
- a bin-mean recalibration allowed to use the test labels - an upper bound on any
  rescaling, not a usable model - also reaches only about 0.03

**Report this as a result about the model that was tested, not as a law about the
problem.** It shows rescaling is not the missing ingredient, so a different
retransformation or a Tweedie or raw-scale objective is unlikely to repay the
run. It does not show that no feature set could do better: the features most
likely to help - the inbound aircraft's delay on its previous leg, and same-day
realised network state - were deliberately excluded from this project and were
never tried. Say that plainly rather than implying the limit is inherent.

Because the model is fitted on a median-like objective, lead with MAE, median
absolute error and the within-15 share; carry RMSE and R squared for
completeness and note they read poorly for this objective.

### Figures

| Name | Content |
|---|---|
| `reg_01_pred_vs_actual` | Predicted against actual minutes, hexbin or alpha-blended scatter with a 45-degree reference line, blue sequential |
| `reg_02_residuals` | Residuals against predicted, showing where the model degrades on long delays |
| `reg_03_feature_importance` | Top 20 features of the winning model, single series, horizontal bars |

Do not plot five model curves. All five go in the results table.

---

## 05 - the two-stage engine

This notebook assembles the deliverable: a flight goes in, a delay probability
and an expected delay in minutes come out.

```
flight -> classifier -> P(delayed)
                     -> if P >= threshold: regressor -> expected minutes late
                     -> else: predicted on time
```

Both stages are the **primary `pre_departure`** models. The post-departure
variants are a reported comparison and never form the delivered engine.

### Evaluate twice - this is the point of the notebook

**Conditional.** The regressor on genuinely delayed test rows. Clean, and it
isolates stage-two quality.

**End to end.** The regressor applied to whatever the classifier flags. This
distribution is not the one the regressor trained on - it contains false
positives, flights that were never going to be late - so error will be worse.
That degradation is a real property of any two-stage design and reporting only
the conditional number would overstate the system.

Report both, side by side, and state plainly which one describes the delivered
engine: the end-to-end number.

Also report a **whole-population** view: mean absolute error in minutes across
all test flights when on-time predictions are scored as zero minutes late. This
is the number a passenger-facing system would actually be judged on, and it is
not the same as either figure above.

### The operating point is not the F1 threshold

Module 2 chose its threshold by maximising F1, which is right for a
classification decision and wrong for feeding a regressor. At that threshold
precision is about 0.31, so roughly seven in ten flagged flights are not
actually delayed - and each one is handed to a regressor that has never seen an
on-time flight and whose target is truncated at fifteen minutes. It will predict
a substantial delay for every one of them.

So sweep the threshold and select the operating point that **minimises
end-to-end error**, chosen on validation like any other threshold. Expect it to
sit above the F1 optimum: fewer flights flagged, but those flagged are far more
likely to be genuinely late. Report both operating points and the curve between
them; there is no single correct choice, and the trade-off is the finding.

### Does the two-stage design earn its complexity?

Train the **winning regressor architecture only** - not a second sweep - on
**all** training flights rather than the delayed subset, predicting
`ArrDelayMinutes` directly for every flight. Then score it against the two-stage
engine on identical terms:

- the same `pre_departure` features and the same temporal split
- the same test rows: all test flights, none excluded
- the same metrics: MAE, RMSE, R², median absolute error, within 15 and 30 minutes

The two-stage engine's whole-population prediction is zero where the classifier
says on time, and the regressor's output otherwise. The single-stage model
predicts directly. Both are then scored against actual arrival delay for every
test flight, so the comparison is like for like.

This is the only way to know whether classify-then-regress beats predicting
minutes directly. If the single-stage model wins, say so plainly - an
architecture assumed rather than tested is not a result. Give it run id
`reg_single_stage_pre_departure_temporal_<model>` so it sits in the registry
beside everything else.

### Figures

| Name | Content |
|---|---|
| `two_01_stage_comparison` | Whole-population MAE: two-stage against single-stage, plus the conditional and end-to-end views, single series |
| `two_02_threshold_tradeoff` | End-to-end MAE and recall against classifier threshold, two series, both operating points marked |

**Look at every figure before calling the module done.** Layout faults -
overlapping labels, clipped titles, collided ticks - pass every assertion in the
notebook and are visible only by opening the PNG.

### Worked example

Close the notebook with a small table of ten test flights: route, scheduled
departure, key weather at both ends, predicted probability, predicted minutes,
actual minutes. A concrete table communicates the engine better than another
aggregate, and it gives the report a closing exhibit.

---

## Acceptance

Module 3 is complete when every regression run has written `metrics.json`, the
five figures are on disk, metrics are reported in minutes rather than log units,
conditional and end-to-end evaluations are both present and clearly labelled,
the whole-population number is reported, and the threshold sensitivity sweep
exists.
