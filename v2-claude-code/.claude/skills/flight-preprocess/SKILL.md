---
name: flight-preprocess
description: Build the modelling table for the flight arrival-delay project - stream the nested flight archives into filtered parquet, parse the hourly weather JSON, verify time-zone alignment, join weather to flights, engineer schedule and weather features, and produce the eight EDA figures. Produces notebooks 01a, 01b, 01c and 02. Use for extraction, weather parsing, merging, feature engineering or EDA on this project.
---

# Module 1 - preprocessing and feature engineering

Read `flight-project` first. The scope, the join policy, the information
boundary and the palette all come from there; this skill does not restate them.

Produces four notebooks in `notebooks/`. Each writes a parquet checkpoint and
skips work already on disk, so an interrupted kernel does not cost a full
re-run. Read `flight-project/references/data_dictionary.md` before writing any
extraction code - the archive structure is nested and the header has a quirk.

---

## 01a - flight extraction

**Input:** `Flight Data.zip` (nested zips, about 5 GB of CSV inside)
**Output:** `data/interim/flights/year=<Y>/month=<M>.parquet`

Twenty-four monthly CSVs of 110 columns each. Never extract them to disk. Open
the nested zip from memory and stream each CSV with `pd.read_csv(..., usecols=KEEP,
chunksize=500_000)`, and inside the chunk loop immediately:

1. filter to `Origin` in the fifteen airports (the wider extraction filter)
2. drop `Cancelled == 1` and `Diverted == 1`
3. cast: HHMM columns to `Int16`, `ArrDel15`/`DepDel15` to `Int8`, delay minutes
   to `float32`, `Carrier`/`Origin`/`Dest` to `category`
4. append to the month's frame

Write one parquet per month and skip any month whose file already exists. That
single guard is what makes a notebook survivable for a job this size.

Measured runtime is about 75 seconds for the full two years on 22 cores - far
cheaper than the file sizes suggest, because `usecols` means 82 of the 110
columns are never parsed. Honour `sample_mode` in the config anyway; it makes a
single-month pass about 4 seconds.

**Report per month:** rows read, rows kept, and the kept fraction. Print a
running total. Silence for forty minutes is indistinguishable from a hang.

A third drop belongs in the same filter: a handful of flights are neither
cancelled nor diverted yet have no recorded arrival at all. They carry no label,
so they are dropped and counted separately rather than passed on as silent
nulls. Measured: exactly one row in 4.98 M.

**Gates.** About 5.0 M rows kept in total. `ArrDel15` null count is zero. No
month is missing.

---

## 01b - weather parsing

**Input:** `weather.zip`, `weather/<AIRPORT>/<YYYY>-<M>.json`
**Output:** `data/interim/weather_hourly.parquet`

Read only the twenty-four months per airport that fall in 2016-2017 - 360 of
the 900 files. Each file is one month; walk `data["weather"]` for days and
`day["hourly"]` for the 24 hourly entries. Every value is a string and must be
cast. Build one tidy row per (airport, date, hour) carrying the twelve columns
in `config.weather.hourly_columns`, with `wx_datetime` as date plus hour.

### The time-zone gate - do not skip this

Weather timestamps are assumed to be local time at each airport, matching the
BTS clock columns. If that assumption is wrong, every weather feature joins to
the wrong hour, the model degrades quietly, and **nothing raises an error**.

Verify it: group mean `tempF` by hour for each airport and find the peak hour.
Solar heating puts the daily maximum in the early afternoon everywhere. If any
airport peaks outside `config.weather.diurnal_peak_hour_range`, stop - do not
carry on and hope.

Plot this as a small-multiple sanity figure but do **not** count it among the
eight report figures; it belongs in the notebook as evidence. Comparing SFO
against JFK is the clearest single check, since a three-hour offset would be
unmissable.

**Gates.** About 263 k rows (15 x 731 x 24). No duplicate (airport, date, hour).
Null rate under 1% per column. Every airport peaks in the afternoon.

---

## 01c - merge

**Input:** the monthly flight parquet and the weather table
**Output:** `data/processed/merged.parquet`

Apply `config.data.model_filter` here, not at extraction - by default both
endpoints must be in the fifteen, so every row carries weather at both ends.

Build the join keys with `attach_hour_timestamp()`:

- `dep_datetime` from `FlightDate` and `CRSDepTime` - the scheduled prediction moment
- `dep_datetime_actual` from `FlightDate` and `DepTime`

**Then convert both, and the weather table, to UTC before joining.** These
timestamps are local civil time at the *origin*; the weather table is local
civil time at *its own* airport. Matching the naive values joins destination
weather by wall-clock label rather than by instant, which is correct for only
32% of flights and gives 34% of them weather from up to three hours ahead of the
departure. Localise with `config.airports_tz` per airport, convert to UTC, and
drop the tz so the merge keys are naive UTC.

Two edge cases fall out of the conversion, both small. The autumn fall-back hour
gives a duplicated local label, so de-duplicate the weather table on
`(airport, wx_utc)` or the `m:1` validation will fail. The spring-forward hour
does not exist locally, so a handful of flight timestamps have no weather row;
expect a join rate a shade under 100% rather than exactly 100%.

Then perform **four** merges, each `validate="m:1"`:

| Block | Left key | Right key |
|---|---|---|
| `wx_orig_sched_*` | `(Origin, dep_datetime)` | `(airport, wx_datetime)` |
| `wx_dest_sched_*` | `(Dest, dep_datetime)` | `(airport, wx_datetime)` |
| `wx_orig_actual_*` | `(Origin, dep_datetime_actual)` | `(airport, wx_datetime)` |
| `wx_dest_actual_*` | `(Dest, dep_datetime_actual)` | `(airport, wx_datetime)` |

`validate="m:1"` is not optional. A duplicated weather key would silently
multiply rows and manufacture near-duplicate records that straddle the split.

The destination blocks use the **departure** timestamp deliberately. Weather in
this dataset is observed rather than forecast, so destination weather at the
scheduled arrival hour would be information from after the prediction moment.
The departure-hour snapshot is genuinely known then. If
`config.weather.dest_policy` is `observed_at_arrival`, build an arrival
timestamp instead, rolling the date forward one day where
`CRSArrTime < CRSDepTime`, and note in the report that this variant is
optimistically biased.

**Gates.** Row count unchanged by every merge. Weather join rate at or above 99%
for each block; investigate rather than dropping if it is lower. Final table
roughly 1.85 M rows, about 37% of the extracted set. Print the null rate per
weather block. Measured join rate is 100.000% on all four blocks.

The scheduled congestion counts are also computed here, on the wider set, and
persisted to `data/interim/sched_congestion.parquet` - 02 needs them but only
01c holds the un-narrowed table. Departure load is complete; arrival load counts
only arrivals originating in the fifteen, and the report says so.

---

## 02 - features and EDA

**Input:** `data/processed/merged.parquet`
**Output:** `data/processed/model_table.parquet`, eight figures

### Features

Build exactly what `feature_contract.yaml` lists under `allowed.engineered` and
`allowed.weather_derived`. Adding anything outside the contract is a change to
the contract, made in `flight-project`, not here.

Three deserve care:

**`schedule_padding`** - `CRSElapsedTime` minus the distance-implied flight
time, fitted as a simple linear relation of `Distance` over the training period.
Airlines pad slack into timetables, and padded flights absorb delay. Purely
schedule-derived, so admissible in both regimes.

**`sched_dep_congestion` / `sched_arr_congestion`** - scheduled departures per
(origin, date, hour) and scheduled arrivals per (destination, date, hour).
Counted from the published timetable, so known in advance. Count these on the
**extraction-level** table before the both-endpoints filter, otherwise the count
understates true airport load.

**The historical rate features** - `carrier_delay_rate`, `route_delay_rate`,
`origin_hour_delay_rate`. These are the one genuine leakage hazard in this
notebook. Compute them on the **training period only** and map them onto
validation and test; computing them over the full table lets test-set outcomes
into training features. With the temporal split this is clean - fit on 2016,
apply to 2017. Under the random split, fit on the training rows only. Smooth
sparse categories toward the global rate and give unseen levels the global rate.

Then call `assert_no_leakage(features, regime, contract)` for **both** regimes
and print the admitted count for each. This is the notebook's most important
cell.

### EDA - eight figures, no more

Each figure must earn a sentence in the report. Every one is single-series, so
blue with no legend; the title names the series. Apply the style with
`set_plot_style()` and save with `savefig()`.

| Name | Content |
|---|---|
| `eda_01_delay_rate_by_month` | delay rate across the 24 months of 2016-2017 |
| `eda_02_delay_rate_by_hour` | delay rate by scheduled departure hour |
| `eda_03_delay_rate_by_dow` | delay rate by day of week |
| `eda_04_delay_rate_by_carrier` | delay rate by carrier, sorted descending |
| `eda_05_delay_rate_by_origin` | delay rate by origin airport, all fifteen, sorted |
| `eda_06_delay_rate_by_weather` | two panels: delay rate by visibility bin and by precipitation bin |
| `eda_07_delay_distribution` | arrival delay minutes for delayed flights, log-scaled x |
| `eda_08_feature_correlation` | correlation heatmap of numeric features, diverging with a gray midpoint |

Figure 6 is the one that justifies the entire weather merge - give it the
clearest treatment. Figure 7 shows the tail the regressor has to survive.
Figure 8 is the only one using a diverging map, because correlation is polar and
zero must read as nothing.

Sort categorical bars by value, not alphabetically. Label axes in plain words
with units. Never a dual y-axis.

**Gates.** Model table written. Both regimes pass the leakage guard. Eight
figures on disk. Print the class balance - expect roughly 19% delayed - and the
final admitted feature count per regime.

---

## Acceptance

Module 1 is complete when `data/processed/model_table.parquet` exists at roughly
1.3-1.5 M rows, every merge held its row count at a join rate of 99% or better,
the diurnal check passed at all fifteen airports, both regimes pass the leakage
guard, and the eight figures are on disk at 200 dpi.
