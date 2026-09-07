# Flight Arrival Delay Prediction (v2)

Predicting whether a flight will arrive 15 or more minutes late, and by how many
minutes, using only what is knowable at scheduled pushback. Two stages: a
classifier decides delayed or not, then a regressor estimates the size of the
delay for the flights it flags.

Data is 1.85 million flights from 15 US airports across 2016 and 2017, from the
BTS on-time records, merged with hourly weather at **both** the origin and the
destination airport.

Full write-up with methodology and figures: [flight_delay_report_claude.pdf](flight_delay_report_claude.pdf)

## What is different from v1

v1 used `DepDelayMinutes` as a feature, so it predicted arrival delay for a
flight that had already taken off. This version draws the line at scheduled
pushback instead and drops every quantity measured after that moment. A feature
contract in `feature_contract.yaml` is checked in code before each fit, so the
boundary is enforced mechanically rather than by remembering to.

That makes the problem much harder, and the scores are much lower. Both are
reported here, because the gap between them is the interesting part.

| Task | Metric | Pre-departure | Post-departure |
|---|---|---|---|
| Classification (XGBoost) | PR-AUC | 0.396 | 0.920 |
| Classification (XGBoost) | ROC-AUC | 0.686 | 0.959 |
| Regression (Random forest) | MAE (min) | 37.38 | 9.29 |
| Regression (Random forest) | Within 15 min | 0.349 | 0.839 |

The post-departure column is roughly what v1 was measuring. It is kept as a
comparison only and never feeds the delivered engine.

## Results

Held-out 2017 test year, 914,387 flights, base rate 0.214.

| Stage | Model | Result |
|---|---|---|
| 1. Will it be delayed? | XGBoost | 0.396 PR-AUC, 0.686 ROC-AUC |
| 2. By how many minutes? | Random forest | 37.38 min MAE, 34.9% within 15 min |

Against a baseline that predicts the training median of 40 minutes for every
delayed flight (38.16 MAE), the regressor gains about 2%. That is a weak result
and the report says so plainly, along with a diagnostic showing the shortfall is
not a scaling artefact that rescaling could repair.

The two-stage chain is worth it on RMSE: 42.70 against 43.13 for a single-stage
regressor trained on all flights, scored on the same rows.

## Key finding

Weather supplies five of the six most important features once the departure
delay is removed. With `DepDelayMinutes` present it dominates everything and the
weather join barely matters, which is why v1 had no particular reason to care
about it.

<img src="figures/clf_03_feature_importance.png" alt="Classifier feature importance" width="620">

Two things the weather join needed that were easy to get wrong:

- Flight timestamps and weather timestamps are both local civil time, but at
  *different* airports for a destination join. Both sides are converted to UTC
  first. Skipping this leaves only 31.8% of flights on the correct destination
  hour.
- The split is temporal, not random: train on 2016 Jan-Oct, validate on Nov-Dec,
  test on all of 2017. A random split puts flights leaving the same airport
  minutes apart on both sides and lets the model memorise the day's weather. It
  is reported alongside, and it scores higher for exactly that reason.

## How it was built

This version was built with [Claude Code](https://claude.com/claude-code) using
five project skills in `.claude/skills/`. Each one owns a stage and carries the
decisions that stage has to respect, so they do not have to be restated:

| Skill | What it covers |
|---|---|
| `flight-project` | Config, feature contract, leakage guard, run registry. Read first by the rest. |
| `flight-preprocess` | Extraction, weather parsing, the UTC-aligned join, features, EDA |
| `flight-classify` | Stage 1, both regimes and both splits, threshold tuning |
| `flight-regress` | Stage 2 and the two-stage engine |
| `flight-report` | The LaTeX report, with every number read from saved run metrics |

Every metric quoted in the report is generated from `runs/*/metrics.json` rather
than typed in, so re-running a notebook and rebuilding cannot leave a stale
number behind.

## Repo structure

Notebooks run in order.

| Notebook | What it does |
|---|---|
| `01a_flight_extraction.ipynb` | Streams the nested BTS archives to parquet, filtered to 15 airports |
| `01b_weather_parsing.ipynb` | Flattens the weather JSON to one row per airport per hour |
| `01c_merge.ipynb` | Verifies time-zone alignment, joins weather at origin and destination |
| `02_eda_features.ipynb` | Feature engineering and the EDA figures |
| `03_classification.ipynb` | Stage 1, five models, threshold chosen on validation |
| `04_regression.ipynb` | Stage 2 on the delayed subset, log1p target |
| `05_two_stage.ipynb` | The chained engine and its alternatives |

`config.yaml` holds every tunable decision. `feature_contract.yaml` is the
admissible and banned column list per regime. `flight_utils.py` has the shared
helpers. `runs/` is the registry of saved metrics, `report_src/` the editable
report source, `report/` the Overleaf-ready output.

## Running it

Dependencies are in the shared `requirements.txt` at the repository root, which
covers both versions.

```bash
pip install -r ../requirements.txt
```

Python 3.12.6. The raw archives are not in the repo because of their size;
flight data is from the [BTS On-Time Performance database](https://www.transtats.bts.gov/ONTIME/)
and weather is from World Weather Online. Trained models are not included either,
they come to about 4.3 GB and are regenerated by the notebooks.

To rebuild the report from saved metrics without re-running anything:

```bash
python .claude/skills/flight-report/assets/build_tables.py
python .claude/skills/flight-report/assets/flatten.py
```

## Limitations

- Destination weather is an observed snapshot from the departure hour, not a
  forecast for the arrival hour. A working system would use a forecast, which
  covers the right hour but carries its own error. The swap was not tested, so
  these numbers describe the setup as built.
- Predicting the size of a delay is weak, about 2% over a predict-the-median
  baseline with negative R². The features most likely to help were excluded by
  the boundary and not tried.
- Cancelled and diverted flights were dropped, so the system says nothing about
  cancellation.
- Two years, 15 airports, one weather source. Not tested outside that.
