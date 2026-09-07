"""Shared helpers for the flight arrival-delay project.

Config loading, the leakage guard, time alignment, split builders, metrics,
plotting style and the run registry. Nothing analytical belongs here - every
substantive step stays visible in a notebook cell.

Owned by the `flight-project` skill. Do not edit from a notebook.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent

__all__ = [
    "LeakageError",
    "load_config", "load_contract", "paths", "ensure_dirs",
    "hhmm_to_hour", "attach_hour_timestamp",
    "banned_columns", "assert_no_leakage", "select_features",
    "temporal_split", "stratified_split",
    "pick_threshold", "classification_metrics", "regression_metrics",
    "set_plot_style", "PALETTE", "savefig", "sequential_cmap", "diverging_cmap",
    "new_run", "save_metrics", "save_model", "load_metrics", "collect_runs",
]


# --------------------------------------------------------------------- config

def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_contract(path: str | Path = "feature_contract.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def paths(cfg: dict) -> dict[str, Path]:
    return {k: Path(v) for k, v in cfg["paths"].items()}


def ensure_dirs(cfg: dict) -> None:
    for p in paths(cfg).values():
        p.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------ time alignment

def hhmm_to_hour(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split a BTS HHMM clock column into (hour, day_shift).

    BTS encodes times as integers like 1157, and uses 2400 for midnight at the
    end of a day. Flooring rather than rounding to the nearest hour is
    deliberate: rounding 1157 up to 1200 would borrow the *next* hour's weather
    observation, which is not yet known at 11:57.

    Returns hour in 0..23 and a day shift of 0 or 1 (2400 -> hour 0, next day).
    """
    v = pd.to_numeric(series, errors="coerce")
    hour = np.floor(v / 100.0)
    day_shift = (hour >= 24).astype("float")
    hour = np.mod(hour, 24)
    return (
        pd.Series(hour, index=series.index).astype("Int16"),
        pd.Series(day_shift, index=series.index).astype("Int8"),
    )


def attach_hour_timestamp(
    df: pd.DataFrame,
    date_col: str,
    hhmm_col: str,
    out_col: str,
    extra_day_shift: pd.Series | None = None,
) -> pd.DataFrame:
    """Build an hour-resolution timestamp from a date column and an HHMM column.

    `extra_day_shift` adds further whole days - used for arrivals that land
    after midnight, where the scheduled arrival clock reads earlier than the
    scheduled departure clock.
    """
    hour, day_shift = hhmm_to_hour(df[hhmm_col])
    shift = day_shift.astype("float").fillna(0.0)
    if extra_day_shift is not None:
        shift = shift + extra_day_shift.astype("float").fillna(0.0)

    base = pd.to_datetime(df[date_col], errors="coerce")
    df[out_col] = (
        base
        + pd.to_timedelta(shift, unit="D")
        + pd.to_timedelta(hour.astype("float"), unit="h")
    )
    return df


# -------------------------------------------------------------- leakage guard

class LeakageError(AssertionError):
    """Raised when a banned column reaches a model matrix."""


def banned_columns(columns, regime: str, contract: dict) -> list[str]:
    """Return the subset of `columns` that is inadmissible under `regime`."""
    if regime not in ("pre_departure", "post_departure"):
        raise ValueError(f"unknown regime: {regime!r}")

    names = set(contract.get("banned_always") or [])
    patterns = list(contract.get("banned_patterns_always") or [])

    if regime == "pre_departure":
        names |= set(contract.get("banned_pre_departure") or [])
        patterns += list(contract.get("banned_patterns_pre_departure") or [])
    else:
        patterns += list(contract.get("banned_patterns_post_departure") or [])

    compiled = [re.compile(p) for p in patterns]
    hits = [
        c for c in columns
        if c in names or any(rx.search(c) for rx in compiled)
    ]
    return sorted(set(hits))


def assert_no_leakage(columns, regime: str, contract: dict) -> None:
    """Hard-fail if any inadmissible column is present.

    Every notebook that builds a feature matrix must call this. A notebook that
    skips it is incorrect.
    """
    hits = banned_columns(columns, regime, contract)
    if hits:
        raise LeakageError(
            f"{len(hits)} inadmissible column(s) in the {regime} matrix: "
            + ", ".join(hits)
            + "\nThese are not knowable at the prediction moment. "
              "Drop them or change the regime - do not relax the contract."
        )


def select_features(df: pd.DataFrame, regime: str, contract: dict) -> list[str]:
    """Admissible feature columns present in `df`, guard already applied."""
    drop = set(banned_columns(df.columns, regime, contract))
    drop |= set(contract.get("identifiers") or [])
    drop |= set((contract.get("excluded_by_choice") or {}).keys())
    feats = [c for c in df.columns if c not in drop]
    assert_no_leakage(feats, regime, contract)
    return feats


# -------------------------------------------------------------------- splits

def temporal_split(df: pd.DataFrame, cfg: dict, date_col: str = "FlightDate"):
    """Train 2016 Jan-Oct, validate 2016 Nov-Dec, test all of 2017.

    The headline split. A random split would place flights leaving the same
    airport minutes apart on both sides, letting the model memorise the day's
    weather and congestion.
    """
    spec = cfg["splits"]["temporal"]
    d = pd.to_datetime(df[date_col])
    year, month = d.dt.year, d.dt.month

    def mask(part):
        s = spec[part]
        return (year == s["year"]) & (month.isin(s["months"]))

    return mask("train"), mask("val"), mask("test")


def stratified_split(df: pd.DataFrame, cfg: dict, label_col: str):
    """60/20/20 stratified on the label. Reported alongside the temporal split.

    The gap between the two is the same-day leakage a random split hides.
    """
    from sklearn.model_selection import train_test_split

    spec = cfg["splits"]["stratified_random"]
    seed = cfg["seed"]
    idx = np.arange(len(df))
    y = df[label_col].to_numpy()

    train_idx, rest_idx = train_test_split(
        idx, train_size=spec["train"], stratify=y, random_state=seed
    )
    val_share = spec["val"] / (spec["val"] + spec["test"])
    val_idx, test_idx = train_test_split(
        rest_idx, train_size=val_share, stratify=y[rest_idx], random_state=seed
    )

    def mask(sel):
        m = np.zeros(len(df), dtype=bool)
        m[sel] = True
        return pd.Series(m, index=df.index)

    return mask(train_idx), mask(val_idx), mask(test_idx)


# -------------------------------------------------------------------- metrics

def pick_threshold(y_true, y_prob, objective: str = "f1") -> float:
    """Choose the decision threshold on the VALIDATION split. Never on test."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if objective != "f1":
        raise ValueError(f"unsupported threshold objective: {objective!r}")
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(
            (precision + recall) > 0,
            2 * precision * recall / (precision + recall),
            0.0,
        )
    # precision_recall_curve returns one more point than thresholds
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def classification_metrics(y_true, y_prob, threshold: float) -> dict:
    """Imbalance-aware. Accuracy is included for completeness, never as a headline
    - at a 19% base rate, predicting 'never delayed' scores about 81%."""
    from sklearn.metrics import (
        accuracy_score, average_precision_score, balanced_accuracy_score,
        confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    )

    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_rate": float(np.mean(y_true)),
        "n": int(len(y_true)),
    }


def regression_metrics(y_true_minutes, y_pred_minutes) -> dict:
    """Reported in real minutes. Callers holding log1p predictions must call
    np.expm1 before passing them in."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    yt = np.asarray(y_true_minutes, dtype=float)
    yp = np.asarray(y_pred_minutes, dtype=float)
    return {
        "mae_minutes": float(mean_absolute_error(yt, yp)),
        "rmse_minutes": float(np.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
        "median_abs_error_minutes": float(np.median(np.abs(yt - yp))),
        # The interpretable one: how often are we within a quarter of an hour?
        "within_15min": float(np.mean(np.abs(yt - yp) <= 15)),
        "within_30min": float(np.mean(np.abs(yt - yp) <= 30)),
        "n": int(len(yt)),
    }


# ------------------------------------------------------------------- plotting

PALETTE = {
    "series": ["#2a78d6", "#eb6834", "#1baf7a"],   # blue, orange, aqua
    "sequential": ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"],
    "diverging": {"low": "#2a78d6", "mid": "#f0efec", "high": "#e34948"},
    "text_primary": "#0b0b0b",
    "text_secondary": "#52514e",
    "grid": "#e4e3df",
    "surface": "#ffffff",
}


def set_plot_style(cfg: dict | None = None) -> None:
    """Light mode only - these figures are printed on white.

    The three-hue categorical order is validated for colour-vision deficiency at
    all pairs. Aqua sits below 3:1 contrast on white, so any chart using the
    third slot must direct-label it rather than rely on the legend alone. More
    than three series belongs in a table, not a chart.
    """
    import matplotlib as mpl

    dpi = (cfg or {}).get("viz", {}).get("dpi", 200)
    mpl.rcParams.update({
        "figure.figsize": (6.4, 3.8),      # fits a single LaTeX column unscaled
        "figure.dpi": 110,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "figure.facecolor": PALETTE["surface"],
        "axes.facecolor": PALETTE["surface"],
        "axes.edgecolor": PALETTE["grid"],
        "axes.labelcolor": PALETTE["text_secondary"],
        "axes.titlecolor": PALETTE["text_primary"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "xtick.color": PALETTE["text_secondary"],
        "ytick.color": PALETTE["text_secondary"],
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.prop_cycle": mpl.cycler(color=PALETTE["series"]),
    })


def sequential_cmap():
    """One hue, light to dark. For magnitude only - never a rainbow."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("flt_seq", PALETTE["sequential"])


def diverging_cmap():
    """Two hues with a neutral gray midpoint. For polar quantities such as
    correlation, where zero must read as 'nothing'."""
    from matplotlib.colors import LinearSegmentedColormap
    d = PALETTE["diverging"]
    return LinearSegmentedColormap.from_list("flt_div", [d["low"], d["mid"], d["high"]])


def savefig(fig, name: str, cfg: dict) -> Path:
    """Save at report resolution with a fixed bounding box, so the figure drops
    into LaTeX unscaled."""
    out_dir = Path(cfg["paths"]["figures"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.png"
    fig.savefig(out, dpi=cfg.get("viz", {}).get("dpi", 200), bbox_inches="tight")
    return out


# -------------------------------------------------------------- run registry

def new_run(cfg: dict, module: str, regime: str, split: str, model: str) -> Path:
    run_id = f"{module}_{regime}_{split}_{model}"
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_metrics(run_dir: Path, payload: dict) -> Path:
    payload = dict(payload)
    payload.setdefault("run_id", run_dir.name)
    payload.setdefault("written_at", datetime.now().isoformat(timespec="seconds"))
    out = Path(run_dir) / "metrics.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return out


def load_metrics(run_dir: Path) -> dict:
    with open(Path(run_dir) / "metrics.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def collect_runs(cfg: dict) -> pd.DataFrame:
    """Every run's metrics as one frame. The report skill reads this rather than
    having numbers retyped into LaTeX."""
    rows = []
    for p in sorted(Path(cfg["paths"]["runs"]).glob("*/metrics.json")):
        # Runs whose id starts with an underscore are diagnostics, not results:
        # the HistGradientBoosting cross-check and any search scratch. Excluding
        # them here means the report cannot accidentally include one.
        if p.parent.name.startswith("_"):
            continue
        with open(p, "r", encoding="utf-8") as fh:
            m = json.load(fh)
        flat = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
        for key in ("test", "val"):
            for k, v in (m.get(key) or {}).items():
                if not isinstance(v, (dict, list)):
                    flat[f"{key}_{k}"] = v
        rows.append(flat)
    return pd.DataFrame(rows)


def save_model(cfg: dict, run_dir: Path, model, name: str = "model") -> Path:
    """Compressed - an uncompressed forest on this row count runs to gigabytes.

    Saved models are reusable and freely deletable; metrics and figures persist
    separately, so nothing downstream breaks if they are removed.
    """
    out_dir = Path(cfg["paths"]["models"]) / Path(run_dir).name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.joblib"
    joblib.dump(model, out, compress=3)
    return out
