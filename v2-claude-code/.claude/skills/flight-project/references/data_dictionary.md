# Data dictionary

Verified against the actual archives. Read this before writing extraction code
rather than guessing at structure.

## Flight archive

`Flight Data.zip` contains two **nested** zips - not CSVs directly:

```
Flight Data.zip
  Flight Data/2016_original.zip
  Flight Data/2017_original.zip
```

Each nested zip holds twelve monthly directories:

```
2016/On_Time_On_Time_Performance_2016_<M>/On_Time_On_Time_Performance_2016_<M>.csv
2016/On_Time_On_Time_Performance_2016_<M>/readme.html      (ignore)
```

Each CSV is 190-227 MB, **110 columns**, roughly 450-500k rows. Twenty-four
files, about 5 GB uncompressed in total. Never extract them all to disk - open
the nested zip in memory and stream each CSV with `chunksize`.

Reading a nested member:

```python
outer = zipfile.ZipFile("Flight Data.zip")
inner = zipfile.ZipFile(io.BytesIO(outer.read("Flight Data/2016_original.zip")))
with inner.open(member_name) as fh:
    for chunk in pd.read_csv(fh, usecols=KEEP, chunksize=500_000, low_memory=False):
        ...
```

**The header has a trailing empty field**, so the row parses to 110 columns with
the last unnamed. Pass an explicit `usecols` list and it is ignored.

### Columns kept at extraction

Twenty-eight of the 110. Post-outcome columns are retained in the parquet
because the targets and the secondary regime need them - the feature contract,
not the extraction step, is what keeps them out of a model matrix.

| Group | Columns |
|---|---|
| Calendar | `Year`, `Quarter`, `Month`, `DayofMonth`, `DayOfWeek`, `FlightDate` |
| Identity | `Carrier`, `Origin`, `Dest`, `OriginAirportID`, `DestAirportID` |
| Schedule | `CRSDepTime`, `CRSArrTime`, `CRSElapsedTime`, `Distance`, `DistanceGroup` |
| Departure observables | `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`, `TaxiOut`, `WheelsOff` |
| Targets | `ArrDel15`, `ArrDelayMinutes`, `ArrDelay` |
| Filters | `Cancelled`, `Diverted`, `ArrTime` |

`ArrTime` is kept only for the alignment sanity check in `01c` and is banned
from every model matrix.

### Time encoding

`CRSDepTime`, `DepTime`, `CRSArrTime`, `ArrTime` are HHMM integers - `1157`
means 11:57 **local time at the relevant airport**. `2400` means midnight at the
end of the day, so it maps to hour 0 of the following day. `hhmm_to_hour()`
handles both.

Flights that depart before midnight and land after it have
`CRSArrTime < CRSDepTime`; any arrival timestamp must roll the date forward by
one day. This matters only for derived arrival features and for the alternative
`observed_at_arrival` weather policy, since the default join keys everything on
the departure hour.

### Rows to drop

`Cancelled == 1` or `Diverted == 1` have a null `ArrDel15` and are dropped -
about 1.5-2% of rows. State this in the report: the model is therefore silent
about cancellations, which is arguably the outcome passengers care most about.

## Weather archive

`weather.zip`, 900 files, `weather/<AIRPORT>/<YYYY>-<M>.json`. Exactly the
fifteen airports, sixty months each (2013-2017). Only the twenty-four months of
2016-2017 per airport are needed - 360 files.

Shape:

```
{"data": {"weather": [ <one object per day> ]}}
```

Each day object carries `date` as `"YYYY-MM-DD"` plus daily aggregates
(`maxtempF`, `mintempC`, `sunHour`, `totalSnow_cm`, `uvIndex`, `astronomy`) and
an `hourly` list. **`hourly` has all 24 entries** - no three-hourly
interpolation is needed.

Each hourly entry has `time` as `"0"`, `"100"`, ... `"2300"`, so
`hour = int(time) // 100`. All values are **strings** and must be cast.

Fields used:

| Field | Cast |
|---|---|
| `tempF`, `WindChillF`, `DewPointF` | int |
| `humidity`, `pressure`, `visibility`, `cloudcover` | int |
| `windspeedKmph`, `WindGustKmph`, `winddirDegree` | int |
| `precipMM` | float |
| `weatherCode` | int, treated as categorical |

Ignored: the Celsius and Miles duplicates, `weatherIconUrl`, `weatherDesc`,
`FeelsLike*`, `HeatIndex*`, `winddir16Point`.

### Time zone: two clocks, one of them elsewhere

Both sources use **local civil time**, and both follow daylight saving. The
evidence is the `astronomy` block in the raw weather JSON, which is not parsed
into the tidy table but settles the question: JFK sunrise reads `05:24 AM` on 15
June 2016, which is EDT. Local standard time would read 04:24. PHX, which never
observes DST, matches MST exactly.

**Do not try to establish this from the diurnal temperature curve.** The hourly
series is smooth and near-linear between three-hour anchors (20 of 22 interior
hours equal the mean of their neighbours), so it cannot resolve a one-hour
shift, and the peak-hour argmax looks identical under either convention. That
test is only strong enough to rule out UTC storage, which it does: a UTC file
would put SFO and JFK peaks three hours apart, and they are not.

Consequences for the join:

- **Origin weather needs no conversion.** The flight clock and the weather are
  local civil time at the same airport, so the naive timestamps agree.
- **Destination weather does.** A departure timestamp is a reading on the
  *origin's* clock; destination weather is indexed on the *destination's*. On a
  cross-zone route the same wall-clock label is a different physical instant.
  Measured on the modelling table, only 31.8% of flights land on the correct
  destination hour; 34.0% pick up weather from up to three hours in the future,
  which is the leak the departure-hour snapshot policy exists to prevent.

Both sides are therefore converted to UTC before joining, using the IANA zone
per airport in `config.airports_tz`. Converting the origin side is a no-op in
effect but keeps one code path.


## Expected volumes

Rough figures for validating a run rather than exact counts:

| Stage | Rows |
|---|---|
| All flights, 2016-2017 | about 11.3 M |
| Origin in the fifteen (extraction) | 4.98 M measured |
| Both endpoints in the fifteen (modelling) | 1.85 M measured |
| After dropping cancelled and diverted | about 2% fewer |
| Weather hourly table, 2016-2017 | 15 x 731 x 24, about 263 k |
| Delayed subset for regression | 388 k measured, 20.96% of the modelling table |

A merged table far outside these ranges means a filter or a join is wrong.
