from __future__ import annotations

from typing import Iterable

import pandas as pd

from energy_benchmark.weather import join_weather


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    timestamp = pd.to_datetime(out["timestamp"])
    out["hour"] = timestamp.dt.hour
    out["dayofweek"] = timestamp.dt.dayofweek
    out["month"] = timestamp.dt.month
    out["dayofyear"] = timestamp.dt.dayofyear
    out["is_weekend"] = timestamp.dt.dayofweek.isin([5, 6]).astype(int)
    return out


def feature_columns_for_set(df: pd.DataFrame, feature_set: str) -> list[str]:
    calendar = ["hour", "dayofweek", "month", "dayofyear", "is_weekend"]
    if feature_set == "calendar_only":
        return [column for column in calendar if column in df.columns]
    if feature_set == "weather_observed":
        blocked = {"series_id", "timestamp", "load_mw", "load_mw_observed", "is_missing_load"}
        return [column for column in df.columns if column not in blocked]
    raise ValueError(f"Unknown feature set: {feature_set}")


def build_feature_frame(
    panel: pd.DataFrame,
    weather: pd.DataFrame,
    *,
    feature_set: str,
    configured_weather_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    base = add_calendar_features(panel)
    if feature_set == "calendar_only":
        return base
    if feature_set == "weather_observed":
        merged = join_weather(base, weather)
        if configured_weather_columns:
            keep = {
                "series_id",
                "timestamp",
                "load_mw",
                "load_mw_observed",
                "is_missing_load",
                "hour",
                "dayofweek",
                "month",
                "dayofyear",
                "is_weekend",
            }
            keep.update(column for column in configured_weather_columns if column in merged.columns)
            merged = merged[[column for column in merged.columns if column in keep]]
        return fill_feature_nans(merged)
    raise ValueError(f"Unknown feature set: {feature_set}")


def fill_feature_nans(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    safe_zero_columns = {"prcp_mm", "snow_mm", "tsun_min"}
    for column in out.columns:
        if column in {"series_id", "timestamp", "load_mw", "load_mw_observed", "is_missing_load"}:
            continue
        if not pd.api.types.is_numeric_dtype(out[column]):
            coerced = pd.to_numeric(out[column], errors="coerce")
            if coerced.notna().any() or column in safe_zero_columns:
                out[column] = coerced
            else:
                continue
        if not pd.api.types.is_numeric_dtype(out[column]):
            continue
        out[column] = out.groupby("series_id")[column].transform(
            lambda values: values.interpolate(limit_direction="both").ffill().bfill()
        )
        if column in safe_zero_columns:
            out[column] = out[column].fillna(0)
        else:
            median = out[column].median()
            out[column] = out[column].fillna(0 if pd.isna(median) else median)
    return out


def assert_no_target_leakage(feature_df: pd.DataFrame, covariate_columns: list[str]) -> None:
    forbidden = {"load_mw", "load_mw_observed", "target", "y"}
    leaking = forbidden.intersection(covariate_columns)
    if leaking:
        raise ValueError(f"Target columns cannot be used as covariates: {sorted(leaking)}")
    missing = [column for column in covariate_columns if column not in feature_df.columns]
    if missing:
        raise ValueError(f"Covariates are missing from feature frame: {missing}")
