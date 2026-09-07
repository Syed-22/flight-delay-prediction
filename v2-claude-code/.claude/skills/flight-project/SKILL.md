---
name: flight-project
description: Shared foundation for the flight arrival-delay prediction project - the config, the feature contract, the leakage guard, plotting conventions, and the run registry. Read this before flight-preprocess, flight-classify, flight-regress, or flight-report; invoke it directly to scaffold the project or to change a project-wide decision such as the split strategy, the weather join policy, or the airport list.
---

# Flight arrival-delay project - foundation

This skill owns the decisions every other skill in the project depends on. It
does no modelling. Its job is to make sure the other four skills cannot drift
apart, and that leakage is caught by an assertion rather than by memory.

**Never restate or re-derive the decisions below inside a notebook.** Notebooks
read them from `config.yaml` and `feature_contract.yaml`. If a decision needs to
change, it changes here and everything downstream inherits it.

## Objective

Predict, **before an aircraft departs**, whether a flight will arrive more than
15 minutes late, and for those predicted late, how many minutes late.

Two stages:

1. **Classification** - `ArrDel15`, binary.
2. **Regression** - `ArrDelayMinutes`, trained on genuinely delayed flights.

Chained, they form the delivered engine: a flight goes in, a delay probability
and an expected delay in minutes come out.

## The information boundary

This is the project's central constraint. **A feature is admissible only if its
value is knowable at the moment the prediction is made.** The prediction moment
for the primary model is scheduled pushback.

That rules out three families of column, and the third is the one that quietly
ruins projects like this:

1. **The outcome itself** - actual arrival time, arrival delay in any encoding.
2. **Anything measured en route or after landing** - air time, taxi in, wheels
   on, actual elapsed time. `WheelsOn + TaxiIn` reconstructs `ArrTime` exactly.
3. **The BTS delay-cause columns** - `CarrierDelay`, `WeatherDelay`, `NASDelay`,
   `SecurityDelay`, `LateAircraftDelay`. These are populated only when arrival
   delay reaches 15 minutes, so their non-nullity **is** the label. They look
   like legitimate weather and operations features and will produce a model that
   appears perfect. They are banned unconditionally.

Departure observables - `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`,
`TaxiOut`, `WheelsOff` - are not knowable at scheduled pushback and are banned
from the primary model. They are admissible only in the clearly-labelled
secondary regime described below.

Enforcement is mechanical: every notebook that builds a feature matrix calls
`assert_no_leakage()` from `flight_utils.py`, which raises on any banned column
for the active regime. A notebook that skips this call is incorrect.

## The two regimes

| Regime | Prediction moment | Departure observables | Weather block | Role |
|---|---|---|---|---|
| `pre_departure` | scheduled pushback | banned | `wx_*_sched_*` | **Primary.** All tuning, the delivered engine, the report's headline results. |
| `post_departure` | actual wheels-up | admitted | `wx_*_actual_*` | Secondary. One comparison run per module. |

The secondary regime exists for one reason: arrival delay is approximately
departure delay plus a modest en-route correction, so a model given
`DepDelayMinutes` scores far higher while learning almost nothing. Reporting
both makes the information boundary visible and demonstrates that the primary
model was held to it. It is never the headline and never feeds the delivered
engine.

Expect roughly 0.68-0.75 ROC-AUC pre-departure against roughly 0.95-0.96
post-departure. **A pre-departure score above about 0.85 means something is
leaking** - stop and audit the feature list before continuing.

## Fixed decisions

**Scope.** Fifteen airports: ATL CLT DEN DFW EWR IAH JFK LAS LAX MCO MIA ORD PHX
SEA SFO. Years 2016 and 2017. Extraction keeps every flight whose origin is in
the fifteen (the wider set, so widening later costs no re-extraction); the
modelling table defaults to flights with both endpoints in the fifteen, so every
record carries weather at both ends with no missing-weather story to defend.

**Weather join.** One instant: `CRSDepTime` floored to the hour. Origin and
destination weather are both taken at that instant, giving the destination
snapshot as of the moment of prediction rather than observed arrival-hour
weather, which would be future information. Four blocks are precomputed
(`wx_orig_sched`, `wx_dest_sched`, `wx_orig_actual`, `wx_dest_actual`); the
contract selects by regime.

**The join happens in UTC.** A departure timestamp is a reading on the origin's
clock, so matching it against destination weather indexed on the destination's
clock picks the wrong physical instant on any cross-zone route. Both sides are
converted with the IANA zone in `config.airports_tz` before joining. Skipping
this leaves only 31.8% of flights on the correct destination hour and hands 34%
of them weather from up to three hours in the future. The origin side is
unaffected in practice, since both clocks are local civil time at the same
airport, but it goes through the same conversion so there is one code path.

Weather in the source data is observed, not forecast. Using an observed
destination snapshot from the departure hour is defensible - it is genuinely
known then. Using observed arrival-hour weather would not be. A working system
would use a forecast in place of that snapshot: it covers the right hour but
carries its own error, whereas the snapshot is exact but several hours stale, so
the two are not directly comparable and the swap is not tested here. Say in the
report that the results describe the setup as built; do not apologise for it and
do not claim a forecast could only improve on it.

**Splits.** Both are produced for every model.

- `temporal` (headline): train 2016 Jan-Oct, validate 2016 Nov-Dec, test all of
  2017. The test year is touched exactly once, after hyperparameters and the
  decision threshold are fixed.
- `stratified_random`: 60/20/20 stratified on the label.

The gap between them is the same-day leakage a random split hides - two flights
leaving the same airport twenty minutes apart share a weather row and a
congestion regime, and splitting them across train and test lets the model
memorise the day. Report the gap; it is a finding, not an inconvenience.

**Threshold.** Chosen on the validation split by maximising F1, never on test.
Report the full precision-recall curve so the operating point can be moved
without retraining.

**Imbalance.** Roughly 19% of flights are delayed, so accuracy is not a headline
metric - predicting "never delayed" scores about 81%. Lead with PR-AUC, recall
and precision. Handle imbalance with `class_weight` / `scale_pos_weight` and the
tuned threshold. **Do not use SMOTE or any resampling**; synthetic neighbours
leak across splits and buy nothing here.

**Regression.** Trained on `ArrDel15 == 1` only, target `log1p(ArrDelayMinutes)`,
metrics reported in real minutes after `expm1`. Evaluate twice: on truly-delayed
test rows, and end-to-end on rows the classifier flags, which is the honest
system number because it includes false positives.

**Excluded by choice, not by leakage.** `TailNum` (about 5,000 levels, a
target-encoding hazard), `DepartureDelayGroups` and `ArrivalDelayGroups` (binned
duplicates), and the geographic redundancies such as `OriginCityMarketID` and
`DestWac` - the airport code already carries this at fifteen airports.

**Not built:** prior-leg delay for the same aircraft, and holiday-proximity
features. Both were considered and dropped deliberately. Do not add them.

## Scaffolding

On first invocation, copy from this skill's `assets/` into the project root:

- `config.yaml` - every tunable decision above
- `feature_contract.yaml` - the admissible and banned column sets per regime
- `flight_utils.py` - config loading, the leakage guard, time alignment, split
  builders, metrics, plotting style, run registry

Then create `data/raw`, `data/interim`, `data/processed`, `figures/`, `models/`,
`runs/`, `notebooks/`, `report/`, and a `.gitignore` excluding `data/`,
`models/`, `*.zip`, and `.ipynb_checkpoints/`. Keep `runs/` tracked - it is
small and it is what the report's tables are generated from. Initialise git if absent.

Never edit `flight_utils.py` from a notebook. Change it here.

## Notebooks

Deliverables are notebooks, not pipeline scripts. `flight_utils.py` is a small
helper library - config loading, guards, metrics, plotting style - and nothing
else belongs in it. Every analytical step stays visible in a notebook cell.

| Notebook | Skill | Produces |
|---|---|---|
| `01a_flight_extraction` | flight-preprocess | monthly filtered flight parquet |
| `01b_weather_parsing` | flight-preprocess | hourly weather table, alignment check |
| `01c_merge` | flight-preprocess | merged modelling table |
| `02_eda_features` | flight-preprocess | engineered features, 8 EDA figures |
| `03_classification` | flight-classify | classifier runs, metrics, figures |
| `04_regression` | flight-regress | regressor runs, metrics, figures |
| `05_two_stage` | flight-regress | end-to-end engine evaluation |

Long-running notebooks checkpoint to parquet and skip work already on disk, so
an interrupted kernel does not cost a full re-run.

## Run registry

Every training notebook writes `runs/<run_id>/metrics.json` plus figures into
`figures/`. `run_id` is `<module>_<regime>_<split>_<model>`. The report skill
reads these files; numbers are never retyped into LaTeX by hand.

Models are saved with `joblib.dump(..., compress=3)` into `models/<run_id>/`.
They are reusable and freely deletable - nothing downstream requires them to
exist, since metrics and figures are persisted separately.

## Compute

22 logical cores, 34 GB RAM. Use `n_jobs=-1`.

One trap: `n_jobs=-1` on both a search and its estimator oversubscribes the
cores and runs slower. During hyperparameter search set `n_jobs=-1` on the
search and `n_jobs=1` on the estimator; for a standalone fit use `n_jobs=-1` on
the estimator. Search is `RandomizedSearchCV` with a modest `n_iter` on a
subsample - exhaustive grids would dominate the project's runtime for a fraction
of a point of AUC.

Set `sample_mode: true` in `config.yaml` to run the whole pipeline on one month
while developing. Never report numbers from sample mode.

## Figures

Light mode only; these are printed on white. The palette is validated and fixed
in `flight_utils.set_plot_style()`:

- one series - blue `#2a78d6`, no legend, the title names the series
- two series - blue plus orange `#eb6834`
- three series - add aqua `#1baf7a`, **direct-labelled**, since it sits below
  3:1 contrast on white and may not rely on the legend alone
- more than three - do not. Put the rest in a table.
- magnitude, such as a confusion matrix - blue sequential ramp `#cde2fb` to
  `#0d366b`
- correlation, which is polar - blue-to-red diverging with a gray midpoint
  `#f0efec`, never a hue at the midpoint

Never a dual y-axis. Save at 200 dpi through `flight_utils.savefig()`, which
fixes size and bounding box so figures drop into LaTeX unscaled.

## Acceptance

A change here is complete when `config.yaml` and `feature_contract.yaml` parse,
`assert_no_leakage()` rejects a matrix containing `ArrDelay` under either
regime, and rejects `DepDelayMinutes` under `pre_departure` while admitting it
under `post_departure`.

## Writing

No references to any brief, specification, or recommended column list appear
anywhere in the notebooks, the report, or these skills. Every column is
justified on its own merits: knowable at prediction time, or not.
