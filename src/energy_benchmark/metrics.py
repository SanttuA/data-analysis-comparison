from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


def mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    return float(np.nanmean(np.abs(true - pred)))


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    return float(math.sqrt(np.nanmean((true - pred) ** 2)))


def wape(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    denom = np.nansum(np.abs(true))
    if denom == 0:
        return float("nan")
    return float(np.nansum(np.abs(true - pred)) / denom)


def smape(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    denom = np.abs(true) + np.abs(pred)
    valid = denom != 0
    if not valid.any():
        return float("nan")
    return float(np.nanmean(2 * np.abs(pred[valid] - true[valid]) / denom[valid]))


def mase_denominator(y_train: Iterable[float], seasonality: int) -> float:
    train = np.asarray(list(y_train), dtype=float)
    if len(train) <= seasonality:
        return float("nan")
    diffs = np.abs(train[seasonality:] - train[:-seasonality])
    denom = np.nanmean(diffs)
    if denom == 0 or np.isnan(denom):
        return float("nan")
    return float(denom)


def mase(y_true: Iterable[float], y_pred: Iterable[float], y_train: Iterable[float], seasonality: int) -> float:
    denom = mase_denominator(y_train, seasonality)
    if np.isnan(denom):
        return float("nan")
    return mae(y_true, y_pred) / denom


def pinball_loss(y_true: Iterable[float], y_quantile: Iterable[float], quantile: float) -> float:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_quantile), dtype=float)
    diff = true - pred
    return float(np.nanmean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def interval_coverage(
    y_true: Iterable[float],
    lower: Iterable[float],
    upper: Iterable[float],
) -> float:
    true = np.asarray(list(y_true), dtype=float)
    low = np.asarray(list(lower), dtype=float)
    high = np.asarray(list(upper), dtype=float)
    return float(np.nanmean((true >= low) & (true <= high)))


def interval_width(lower: Iterable[float], upper: Iterable[float]) -> float:
    low = np.asarray(list(lower), dtype=float)
    high = np.asarray(list(upper), dtype=float)
    return float(np.nanmean(high - low))


def score_forecasts(
    forecasts: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    seasonality_hours: int,
) -> pd.DataFrame:
    if forecasts.empty:
        return pd.DataFrame()

    group_cols = ["run_id", "model", "feature_set", "series_id", "origin", "horizon_hours"]
    rows = []
    panel = panel.copy()
    panel["timestamp"] = pd.to_datetime(panel["timestamp"])
    forecasts = forecasts.copy()
    forecasts["origin"] = pd.to_datetime(forecasts["origin"])
    forecasts["timestamp"] = pd.to_datetime(forecasts["timestamp"])

    for keys, group in forecasts.groupby(group_cols, dropna=False):
        key_dict = dict(zip(group_cols, keys))
        train = panel.loc[
            (panel["series_id"] == key_dict["series_id"])
            & (panel["timestamp"] <= key_dict["origin"]),
            "load_mw",
        ]
        row = {
            **key_dict,
            "n": int(len(group)),
            "mae": mae(group["y_true"], group["y_pred"]),
            "rmse": rmse(group["y_true"], group["y_pred"]),
            "wape": wape(group["y_true"], group["y_pred"]),
            "smape": smape(group["y_true"], group["y_pred"]),
            "mase": mase(group["y_true"], group["y_pred"], train, seasonality_hours),
        }
        quantile_columns = {column for column in group.columns if column.startswith("q_")}
        if {"q_0.1", "q_0.9"}.issubset(quantile_columns):
            row["interval_80_coverage"] = interval_coverage(
                group["y_true"], group["q_0.1"], group["q_0.9"]
            )
            row["interval_80_width"] = interval_width(group["q_0.1"], group["q_0.9"])
        for column in sorted(quantile_columns):
            try:
                quantile = float(column.removeprefix("q_"))
            except ValueError:
                continue
            row[f"pinball_{quantile:g}"] = pinball_loss(group["y_true"], group[column], quantile)
        rows.append(row)

    return pd.DataFrame(rows)

