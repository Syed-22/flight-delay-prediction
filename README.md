# Flight Arrival Delay Prediction

Predicting whether a US domestic flight will arrive 15 or more minutes late, and
by how many minutes, from flight records joined with hourly airport weather.

This repository holds two builds of the same problem. The second is not a
refactor of the first; it changes what the model is allowed to know, which
changes the problem.

Data for both is 1.85 million flights at 15 airports over 2016 and 2017, from
the [BTS On-Time Performance database](https://www.transtats.bts.gov/ONTIME/),
merged with World Weather Online hourly observations.

## The two versions

|  | v1 | v2 |
|---|---|---|
| Prediction moment | after the aircraft has departed | at scheduled pushback |
| `DepDelayMinutes` | used as a feature | excluded, by a contract checked in code |
| Weather | origin airport | origin and destination, aligned through UTC |
| Split | stratified random | temporal: 2016 trains, 2017 held out |
| Class imbalance | SMOTE | decision threshold tuned on validation |
| Built | by hand, notebook by notebook | with Claude Code, from five project skills |

v2 was built with [Claude Code](https://claude.com/claude-code). The rules each
stage has to follow - which columns are admissible, how the weather join is
aligned, how the report is generated - live in five skills under
`v2-claude-code/.claude/skills/`, so they are visible in the repository rather
than only in the notebooks.

## Reading the numbers

v1 scores far higher, and the comparison is not a fair one. Departure delay is
not known at the moment v1 claims to predict, so feeding it to the model is
leakage: the score looks better than the model would do in real use. It also
correlates 0.96 with arrival delay, so that one feature does most of the work.
v2 drops it, along with everything else measured after pushback, and answers the
harder question instead: what can be said before the aircraft moves.

v2 also measures the post-departure regime on identical rows, purely as a
control. That column is the like-for-like comparison with v1; v2's own headline
numbers are the pre-departure ones and are much lower by construction.

The takeaway is not that one build is better. It is what the gap costs, and
where the predictive information actually sits once the easy feature is gone.

## Layout

| | |
|---|---|
| [`v1-manual/`](v1-manual/) | The original build. CatBoost classifier, Random Forest regressor. |
| [`v2-claude-code/`](v2-claude-code/) | The pre-departure rebuild, with the report and the skills that produced it. |

Each folder has its own README with results, method and how to run it.

## What is not included

Large files are left out of the repository:

- The raw flight and weather archives, about 600 MB.
- Trained models: about 2.5 GB for v1, about 4.3 GB for v2.
- The intermediate parquet files written between notebooks.

Both versions regenerate all of it by running their notebooks in order. v1 also
keeps `features_dataset.parquet` (22 MB) in the repository, so its modelling
notebooks run without redoing the extraction. v2 keeps its saved run metrics, so
its report can be rebuilt without re-running anything.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.12.6. One shared `requirements.txt` covers both versions; the lines are
grouped by which version needs them.
