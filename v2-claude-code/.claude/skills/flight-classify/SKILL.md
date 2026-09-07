---
name: flight-classify
description: Train and evaluate the delay classifier for the flight arrival-delay project - logistic baseline through tree ensembles to gradient boosting, across both prediction regimes and both split strategies, with the decision threshold tuned on validation and imbalance-aware metrics. Produces notebook 03. Use for classification, model comparison, threshold selection or classifier figures on this project.
---

# Module 2 - classification

Read `flight-project` first. The regimes, splits, threshold policy and imbalance
stance come from there.

Predict `ArrDel15`: will this flight arrive more than fifteen minutes late?
Produces `notebooks/03_classification.ipynb`.

## What gets trained

Six models, in escalating order, so the report can show what each step buys:

| Model | Why it is here |
|---|---|
| `LogisticRegression` | Interpretable floor. Needs scaling and one-hot encoding, inside a `Pipeline`. |
| `DecisionTreeClassifier` | Depth-capped. Shows what a single partition achieves before ensembling. |
| `RandomForestClassifier` | Bagged trees. |
| `ExtraTreesClassifier` | Randomised splits; usually close to the forest, sometimes better and faster. |
| `HistGradientBoostingClassifier` | **Cross-check only - see below.** |
| `XGBClassifier` | `tree_method="hist"`. Expected winner. |

Cheap models first. If the logistic baseline scores near the boosted model,
something is wrong with the features, not right with the baseline.

### HistGradientBoosting is a private cross-check

It is trained but **never reported**. It does not appear in a results table, a
figure, the run comparison, or the report, and it is never eligible to be the
winning model carried into the two-stage engine.

It is the same idea as XGBoost - histogram-based gradient boosting - with a
different implementation and different default regularisation. Its only purpose
is to confirm that a strong boosting result is a property of the model family
rather than of one library's defaults. If the two land in the same place, that
is quiet reassurance; if they diverge sharply, that is a signal to investigate
before trusting the headline.

Give it a `run_id` prefixed `_xcheck_` so the report's `collect_runs()` filter
excludes it by construction rather than by remembering to leave it out. Print
its comparison against XGBoost in the notebook, and nowhere else.

## The matrix

Build it in this order, every time:

1. Load `data/processed/model_table.parquet`.
2. Build the split masks - `temporal_split()` and `stratified_split()`.
3. Select features with `select_features(df, regime, contract)`.
4. **Call `assert_no_leakage()` and print the admitted feature count.**
5. Fit every transformer inside a `Pipeline` on training folds only.

Step 5 is not a formality. A scaler or an encoder fitted before splitting leaks
test-set distribution into training, and it is invisible in the results.

Categoricals (`Carrier`, `Origin`, `Dest`, `route`, `weatherCode`): one-hot for
the linear model; ordinal or native categorical for the trees. Do not
target-encode - it is a leakage hazard for a gain the tree models do not need
here.

**Detect categoricals with `is_numeric_dtype`, never by matching dtype names.**
Under pandas 3 a string column reports its dtype as `str`, not `object`, so a
test like `str(dtype) in ("category", "object")` misses it, sends the column
through `pd.to_numeric(errors="coerce")`, and silently replaces every value with
NaN. Nothing raises until a model refuses to fit, and the traceback points at
the model rather than the cause.

Assert the matrix afterwards: no NaN, no constant columns. Both are what a
mis-encoded column looks like, and catching them at the matrix step turns a
confusing failure deep inside a fit into an immediate, named one.

## Imbalance

The base rate is about 19%, so **accuracy is not a headline metric** - a model
predicting "never delayed" scores about 81%. Lead with PR-AUC, then recall and
precision at the chosen threshold; report ROC-AUC for comparability and accuracy
only for completeness.

Use `class_weight="balanced"` or `scale_pos_weight = neg/pos`. **No SMOTE and no
resampling of any kind.** Synthetic neighbours placed before the split leak
across it, and after the split they buy nothing that the class weight and a
tuned threshold do not.

## Threshold

Fit on train. Predict probabilities on **validation**. Call `pick_threshold()`
to maximise F1. Freeze it. Only then score the test split.

The test year is touched exactly once, after hyperparameters and the threshold
are fixed. A threshold chosen on test is a result reported about a set that is
no longer held out.

## Tuning

`RandomizedSearchCV` with `n_iter` and `cv` from the config, on a subsample of
`search_subsample` rows. Set `n_jobs=-1` on the search and `n_jobs=1` on the
estimator - both at `-1` oversubscribes 22 cores and runs slower. Refit the
winner on the full training split with `n_jobs=-1`.

Search the two ensemble models and XGBoost. Sensible fixed defaults are enough
for the baselines; exhaustive grids would dominate the project's runtime for a
fraction of a point of AUC.

## Runs

Twelve reported runs: five reported models on the primary `pre_departure` regime
under both splits, plus the logistic baseline and the winning model class on
`post_departure` under the temporal split. HistGradientBoosting adds two
unreported cross-check runs alongside.

Every run calls `new_run(cfg, "clf", regime, split, model)` and writes
`metrics.json` holding validation metrics, test metrics, the chosen threshold,
the feature count, fit time and the parameters. Save every fitted model with
`save_model()`.

## Nothing is ever computed twice

This notebook must be **resumable at the level of the individual run**. Adding a
model, fixing a figure, or correcting a caption must never refit work that has
already succeeded. Three caches, all mandatory:

**1. Per-run skip.** Before fitting, check for `runs/<run_id>/metrics.json`. If
it exists, load the saved model from `models/<run_id>/` and the stored metrics,
and skip the fit. Print `cached` for that run so the skip is visible in the
output rather than silent.

**2. Cached feature matrices.** The encoded matrix depends on the *regime* only
- the splits are row masks over the same matrix - so build two matrices, not
four, and cache each to `data/processed/matrix_<regime>.parquet`. Rebuilding the
matrix inside a per-model loop is the single easiest way to waste an hour.

**3. Cached search results.** Write the chosen hyperparameters to
`runs/_search/<model>.json` and read them back if present. Searches run **once**,
on `pre_departure` + temporal, and the winning parameters are reused for the
random split and for `post_departure`. Re-searching per split triples the cost
to re-answer a question whose answer barely moves, and holding the configuration
fixed keeps the split gap a measure of the split rather than of a different
hyperparameter draw.

A `FORCE` list at the top of the notebook names run ids or model names to refit
deliberately; an empty list means reuse everything available. Deleting a run
directory is the other way to force a refit.

Print a summary line at the end: how many runs were fitted, how many were loaded
from cache, and the total wall time. If a "fresh" run of the notebook reports
zero cached runs on a second execution, the caching is broken - fix it before
continuing.

## Expected results

Roughly **0.68-0.75 ROC-AUC pre-departure** against roughly **0.95-0.96
post-departure**. That gap is the point: it shows where the information actually
lives and that the primary model was held to the boundary.

**A pre-departure ROC-AUC above about 0.85 means something is leaking.** Stop and
audit the feature list before continuing - do not report it.

The temporal split should score slightly below the random split. That gap is the
same-day leakage a random split hides, and it is a finding to report, not an
inconvenience to hide.

## Figures

Four, all from the primary regime under the temporal split:

| Name | Content |
|---|---|
| `clf_01_pr_curve` | Precision-recall curves, **top three models only**, direct-labelled |
| `clf_02_confusion_matrix` | Winning model at the chosen threshold, blue sequential ramp, counts annotated in every cell |
| `clf_03_feature_importance` | Top 20 features of the winning model, single series, horizontal bars |
| `clf_04_threshold_sweep` | Precision and recall against threshold, two series, with the chosen point marked |

Three curves is the cap: the third slot is aqua, which sits below 3:1 contrast on
white and must be direct-labelled rather than relying on the legend. All five
reported models go in the results **table**, not the chart.

**Check every figure renders before calling the module done.** Open each saved
PNG and look at it. The validator in the palette guidance checks colour, not
layout - overlapping legends, collided tick labels, clipped titles and empty
axes all pass every assertion in the notebook and are only visible by looking.
A figure regenerated after a caption change must be re-checked, not assumed.

Report a full comparison table across models, regimes and splits. That table,
not a chart, is where the complete picture belongs.

## Acceptance

Module 2 is complete when every run has written `metrics.json`, the four figures
are on disk, the threshold came from validation, pre-departure ROC-AUC sits in
the expected band, and both the regime gap and the split gap are quantified.
