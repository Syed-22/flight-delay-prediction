# Flight Arrival Delay Prediction

Predicting how many minutes late a flight will arrive, using flight records joined with hourly airport weather. It works in two stages: a classifier first decides whether a flight will be delayed, then a regressor estimates by how much.

Data is 1.85 million flights from 15 US airports over 2016 and 2017, taken from the BTS on-time records and merged with World Weather Online hourly weather at the origin airport.

One thing to be clear about upfront: the model uses `DepDelayMinutes`, so it predicts arrival delay after the flight has already taken off. It is not something you could use while booking a ticket. This was a deliberate choice, see [Limitations](#limitations).

Full write-up with methodology and figures: [flight_delay_report.pdf](flight_delay_report.pdf)

## Results

| Stage | Model | Metric |
|---|---|---|
| 1. Will it be delayed? | CatBoost Classifier | 92.05% accuracy, 0.8887 precision, 0.7890 F1 |
| 2. By how many minutes? | Random Forest Regressor | 13.70 min MAE, 18.37 RMSE, R² 0.9478 |

The test set has 370,287 flights, out of which 77,612 (20.96%) arrived 15 or more minutes late.

## Why two stages

Most flights are not delayed. If you train one regressor on all of them, the huge number of zeros dominates the training, and predictions for the long delays end up getting pulled towards the middle.

So I split the problem. A classifier first decides delayed or not delayed. Only the flights it marks as delayed go to the regressor, and that regressor is trained on delayed flights alone, so it never has to deal with the zeros at all.

<img src="figures/fig_8.1_pipeline_architecture.png" alt="Pipeline architecture" width="630">

## Model comparison

### Classification

Trained on SMOTE-balanced training data, evaluated on the untouched test set at the default 0.5 threshold.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8958 | 0.7374 | 0.7805 | 0.7584 | 0.9092 |
| Decision Tree | 0.8618 | 0.6583 | 0.7088 | 0.6826 | 0.8056 |
| Extra Trees | 0.9130 | 0.8230 | 0.7454 | 0.7823 | 0.9280 |
| Random Forest | 0.9124 | 0.8120 | 0.7573 | 0.7837 | 0.9305 |
| XGBoost | 0.9126 | 0.8267 | 0.7374 | 0.7795 | 0.9206 |
| **CatBoost** | **0.9205** | **0.8887** | 0.7094 | **0.7890** | 0.9293 |

<img src="figures/fig_6.2_roc_curves.png" alt="ROC curves" width="600">

I picked CatBoost for the first stage because its higher precision means fewer false positives. That matters here because every false positive gets passed to stage 2, which then has to give a delay estimate for a flight that was not actually delayed. The regressor only ever saw delayed flights in training, so it has no way to output "no delay". CatBoost passes on 6,895 false positives against Random Forest's 13,608.

### Regression

Trained on all flights, before the two-stage split.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 10.8028 | 5.5737 | 0.9334 |
| Decision Tree | 15.0145 | 7.2562 | 0.8713 |
| Extra Trees | 10.3309 | 5.6328 | 0.9391 |
| Random Forest | 10.2691 | 5.6675 | 0.9398 |
| XGBoost | 10.4995 | 5.5033 | 0.9370 |
| **CatBoost** | **10.1511** | **5.4254** | **0.9412** |

## Key finding

CatBoost came out on top in that table. But when I broke the errors down by how long the delay actually was, it did badly on the long ones.

| Delay range (min) | n | CatBoost R² | Random Forest R² |
|---|---|---|---|
| 15-199 | 51,915 | 0.856 | 0.844 |
| 200-399 | 2,698 | 0.748 | 0.712 |
| 400-599 | 242 | 0.736 | 0.782 |
| 600-799 | 94 | 0.370 | 0.812 |
| 800-999 | 77 | **-0.593** | 0.845 |
| 1000+ | 33 | 0.803 | 0.959 |

A negative R² means the model did worse than just predicting the average. In the 800-999 minute band, CatBoost's MAE was 50.6 minutes while Random Forest's was 15.7.

Random Forest is slightly behind on the overall numbers but stays steady in every band, so I used it as the final regressor. The overall metrics hide this completely, because the first band alone holds 51,915 of the 55,059 flights here, which is 94%. The long-delay bands are far too small to move an average.

The bands add up to the 55,059 correctly identified flights. The other 6,895 sent to the regressor were false positives with an actual delay under 15 minutes, so they do not fall into any band.

## Baseline

Departure delay is one of the features and it is already very predictive on its own, so it is fair to ask whether the model is doing anything a simple rule cannot.

The rule: for flights that actually arrived 15 or more minutes late, just predict arrival delay = departure delay.

| | Simple rule | Random Forest | Change |
|---|---|---|---|
| RMSE | 21.420 | 16.561 | -22.7% |
| MAE | 15.826 | 11.758 | -25.7% |
| R² | 0.9145 | 0.9489 | +0.034 |

So the Random Forest cuts MAE by 25.7% and RMSE by 22.7% over the rule. Both already have a high R², which is why that column barely moves. MAE and RMSE show the actual improvement much better.

## Repo structure

The notebooks are meant to be run in order.

| Notebook | What it does |
|---|---|
| `1_flight_processing.ipynb` | Reads 24 monthly BTS files for 2016-2017, filters to 15 airports, drops cancelled and diverted flights, downcasts dtypes |
| `2_weather_processing.ipynb` | Flattens the nested weather JSON into one row per airport per hour |
| `3_merging_eda.ipynb` | Joins weather to flights on origin airport and hour, drops leakage and correlated columns, EDA, writes `features_dataset.parquet` |
| `4_classification.ipynb` | SMOTE, six classifiers, metrics and ROC comparison |
| `5_regression.ipynb` | Six regressors trained on all flights |
| `6_pipeline_binning.ipynb` | Two-stage pipeline, baseline, error analysis by delay range |

`figures/` has the plots used in the report. `features_dataset.parquet` is the final dataset, 1,851,433 rows and 19 features.

## Running it

```bash
git clone https://github.com/Syed-22/flight-delay-prediction.git
cd flight-delay-prediction
pip install -r requirements.txt
```

Python 3.12.6.

The raw flight and weather data are not in the repo because of their size. Flight data is from the [BTS On-Time Performance database](https://www.transtats.bts.gov/ONTIME/) and weather is from World Weather Online. If you only want to reproduce the modelling part, `features_dataset.parquet` is included and notebooks 4 to 6 run directly off it. The trained models are not included either, they come to around 2.4 GB, but they get regenerated when you run the notebooks.

## Limitations

- `DepDelayMinutes` is only known after the flight departs, and it has 0.96 correlation with the target. So this model answers "the flight left 40 minutes late, how late will it land", not "should I book this flight". A pre-flight version would need to drop the departure-delay features, which is a different and harder problem.
- The classifier misses 22,553 delayed flights, 29% of the delayed class. These never reach stage 2, so they get no estimate at all. Fixing this would need threshold tuning on a separate validation split, which this project does not have.
- The delay-range breakdown was only done for the two shortlisted regressors, not all six.
- Only two years of data, 15 airports and one weather source. I have not tested it on anything outside that.
- Weather is joined at the origin airport only. Destination weather probably matters for arrival delay, but I did not use it.
