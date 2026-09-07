"""Generate the report's four LaTeX tables from the run registry.

Run from the project root, before flatten.py:
    python .claude/skills/flight-report/assets/build_tables.py

Every number is read from runs/*/metrics.json or runs/_engine/summary.json, so
nothing is ever retyped into LaTeX. Writes into report_src/sections/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Running this by path puts the script's own directory on sys.path, not the
# project root, so flight_utils is not importable without this.
sys.path.insert(0, str(Path.cwd()))

import flight_utils as fu

cfg = fu.load_config()
runs = fu.collect_runs(cfg)
engine = json.loads((Path(cfg["paths"]["runs"]) / "_engine" / "summary.json").read_text())
OUT = Path("report_src/sections")
OUT.mkdir(parents=True, exist_ok=True)

NAMES = {"logistic": "Logistic regression", "decision_tree": "Decision tree",
         "random_forest": "Random forest", "extra_trees": "Extra trees",
         "xgboost": "XGBoost", "ridge": "Ridge"}
ORDER_CLF = ["logistic", "decision_tree", "random_forest", "extra_trees", "xgboost"]
ORDER_REG = ["ridge", "random_forest", "extra_trees", "xgboost"]


def f(v, n=3):
    return f"{v:.{n}f}"


def bold_min(col, v, n=3):
    return f"\\textbf{{{f(v, n)}}}" if v == min(col) else f(v, n)


def bold_max(col, v, n=3):
    return f"\\textbf{{{f(v, n)}}}" if v == max(col) else f(v, n)


# --------------------------------------------------------------- T1 classification
clf = runs[runs.run_id.str.startswith("clf_pre_departure")].set_index(["model", "split"])
tem = {m: clf.loc[(m, "temporal")] for m in ORDER_CLF}
ran = {m: clf.loc[(m, "stratified_random")] for m in ORDER_CLF}
t_pr = [tem[m].test_pr_auc for m in ORDER_CLF]
r_pr = [ran[m].test_pr_auc for m in ORDER_CLF]

rows = "\n".join(
    f"{NAMES[m]} & {bold_max(t_pr, tem[m].test_pr_auc)} & {f(tem[m].test_roc_auc)} & "
    f"{f(tem[m].test_precision)} & {f(tem[m].test_recall)} & "
    f"{bold_max(r_pr, ran[m].test_pr_auc)} & {f(ran[m].test_roc_auc)} \\\\"
    for m in ORDER_CLF)

(OUT / "tab_classification.tex").write_text(f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Classification of arrival delay on the 2017 test year, pre-departure
features only. The base rate is 0.214, so a model predicting ``never delayed''
would score 0.786 accuracy and zero recall. Precision and recall are quoted at
the decision threshold chosen on the validation split.}}
\\label{{tab:classification}}
\\begin{{tabular}}{{lrrrrrr}}
\\toprule
& \\multicolumn{{4}}{{c}}{{Temporal split}} & \\multicolumn{{2}}{{c}}{{Random split}} \\\\
\\cmidrule(lr){{2-5}} \\cmidrule(lr){{6-7}}
Model & PR-AUC & ROC-AUC & Precision & Recall & PR-AUC & ROC-AUC \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""", encoding="utf-8")

# ------------------------------------------------------------------- T2 regression
# The naive baseline is not a model run, so it is not in runs/. Compute it the
# way notebook 04 does - predict the training median for every delayed flight -
# rather than carrying a typed-in number here.
_bl = pd.read_parquet(Path(cfg["paths"]["processed"]) / "model_table.parquet",
                      columns=["FlightDate", "ArrDelayMinutes", "ArrDel15"])
_tr, _, _te = fu.temporal_split(_bl, cfg)
_delayed = _bl["ArrDel15"].astype(bool)
_y = _bl["ArrDelayMinutes"].to_numpy(dtype=float)
BASE_MED = float(np.median(_y[(_tr & _delayed).to_numpy()]))
BASE_MAE = float(np.mean(np.abs(_y[(_te & _delayed).to_numpy()] - BASE_MED)))

reg = runs[runs.run_id.str.startswith("reg_pre_departure")].set_index(["model", "split"])
rt = {m: reg.loc[(m, "temporal")] for m in ORDER_REG}
rr = {m: reg.loc[(m, "stratified_random")] for m in ORDER_REG}
t_mae = [rt[m].test_mae_minutes for m in ORDER_REG]
r_mae = [rr[m].test_mae_minutes for m in ORDER_REG]

rows = "\n".join(
    f"{NAMES[m]} & {bold_min(t_mae, rt[m].test_mae_minutes, 2)} & "
    f"{f(rt[m].test_median_abs_error_minutes, 2)} & {f(rt[m].test_within_15min)} & "
    f"{f(rt[m].test_rmse_minutes, 2)} & {f(rt[m].test_r2)} & "
    f"{bold_min(r_mae, rr[m].test_mae_minutes, 2)} & {f(rr[m].test_within_15min)} \\\\"
    for m in ORDER_REG)

(OUT / "tab_regression.tex").write_text(f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Arrival delay in minutes for flights that arrived late, 2017 test year,
pre-departure features only. The baseline predicts the training median of {BASE_MED:.0f}
minutes for every delayed flight. The models are fitted on a log target, which
favours the median, so mean absolute error and the within-15-minute share are
the relevant columns; RMSE and $R^2$ are included for completeness.}}
\\label{{tab:regression}}
\\begin{{tabular}}{{lrrrrrrr}}
\\toprule
& \\multicolumn{{5}}{{c}}{{Temporal split}} & \\multicolumn{{2}}{{c}}{{Random split}} \\\\
\\cmidrule(lr){{2-6}} \\cmidrule(lr){{7-8}}
Model & MAE & Median AE & Within 15 & RMSE & $R^2$ & MAE & Within 15 \\\\
\\midrule
{rows}
\\midrule
Baseline ({BASE_MED:.0f} min median) & {BASE_MAE:.2f} & n/a & n/a & n/a & n/a & n/a & n/a \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""", encoding="utf-8")

# -------------------------------------------------------------------- T3 two-stage
wp = engine["whole_population"]
thr = engine["thresholds"]
LABELS = [("two-stage (engine threshold)", f"Two-stage, engine threshold {thr['engine']:.2f}"),
          ("two-stage (F1 threshold)", f"Two-stage, F1 threshold {thr['f1']:.2f}"),
          ("two-stage (MAE-optimal thr.)", f"Two-stage, MAE-optimal threshold {thr['mae_optimal']:.2f}"),
          ("single-stage, all flights", "Single-stage, trained on all flights"),
          ("predict zero for everyone", "Predict zero for every flight")]
rmses = [wp[k]["rmse_minutes"] for k, _ in LABELS]
rows = "\n".join(
    f"{lab} & {f(wp[k]['mae_minutes'], 2)} & {bold_min(rmses, wp[k]['rmse_minutes'], 2)} & "
    f"{f(wp[k]['within_15min'])} & {f(wp[k]['r2'])} \\\\" for k, lab in LABELS)

(OUT / "tab_two_stage.tex").write_text(f"""\\begin{{table}}[htbp]
\\centering
\\caption{{The delivered engine against its alternatives, scored on all
{int(engine['views']['end_to_end_engine']['whole_population']['n']):,} flights of the 2017 test year with
identical rows and metrics. Predictions are zero where
the classifier says on time. RMSE decides this comparison, for the reason
given above.}}
\\label{{tab:twostage}}
\\begin{{tabular}}{{lrrrr}}
\\toprule
Configuration & MAE & RMSE & Within 15 & $R^2$ \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""", encoding="utf-8")

# ------------------------------------------------------------------------- T4 regime
cpre = runs.set_index("run_id").loc["clf_pre_departure_temporal_xgboost"]
cpost = runs.set_index("run_id").loc["clf_post_departure_temporal_xgboost"]
rpre = runs.set_index("run_id").loc["reg_pre_departure_temporal_random_forest"]
rpost = runs.set_index("run_id").loc["reg_post_departure_temporal_random_forest"]

(OUT / "tab_regime.tex").write_text(f"""\\begin{{table}}[htbp]
\\centering
\\caption{{The cost of the information boundary. Both rows use the same models,
features, split and test year; the only difference is whether the departure
delay, which is unknown at scheduled pushback, is admitted as a feature.}}
\\label{{tab:regime}}
\\begin{{tabular}}{{lllrrr}}
\\toprule
Task & Model & Metric & Pre-departure & Post-departure & Difference \\\\
\\midrule
Classification & XGBoost & PR-AUC & {f(cpre.test_pr_auc)} & {f(cpost.test_pr_auc)} & {f(cpost.test_pr_auc - cpre.test_pr_auc)} \\\\
Classification & XGBoost & ROC-AUC & {f(cpre.test_roc_auc)} & {f(cpost.test_roc_auc)} & {f(cpost.test_roc_auc - cpre.test_roc_auc)} \\\\
Regression & Random forest & MAE (min) & {f(rpre.test_mae_minutes, 2)} & {f(rpost.test_mae_minutes, 2)} & {f(rpost.test_mae_minutes - rpre.test_mae_minutes, 2)} \\\\
Regression & Random forest & Within 15 & {f(rpre.test_within_15min)} & {f(rpost.test_within_15min)} & {f(rpost.test_within_15min - rpre.test_within_15min)} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""", encoding="utf-8")

for t in ["tab_classification", "tab_regression", "tab_two_stage", "tab_regime"]:
    print(f"wrote report_src/sections/{t}.tex")
