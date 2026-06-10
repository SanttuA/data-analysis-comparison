from __future__ import annotations

import pandas as pd
import pytest

from energy_benchmark.features import add_calendar_features, assert_no_target_leakage, build_feature_frame, fill_feature_nans
from energy_benchmark.weather import join_weather, normalize_weather_frame


def test_calendar_features_are_numeric_and_expected() -> None:
    df = pd.DataFrame(
        {
            "series_id": ["PJME"],
            "timestamp": [pd.Timestamp("2020-01-04 03:00")],
            "load_mw": [100.0],
        }
    )
    out = add_calendar_features(df)
    assert out.loc[0, "hour"] == 3
    assert out.loc[0, "dayofweek"] == 5
    assert out.loc[0, "is_weekend"] == 1


def test_target_leakage_guard_blocks_target_columns() -> None:
    df = pd.DataFrame({"timestamp": [pd.Timestamp("2020-01-01")], "load_mw": [1.0], "hour": [0]})
    with pytest.raises(ValueError, match="Target columns"):
        assert_no_target_leakage(df, ["hour", "load_mw"])


def test_weather_normalization_renames_meteostat_columns() -> None:
    raw = pd.DataFrame(
        {
            "time": pd.date_range("2020-01-01", periods=2, freq="h"),
            "temp": [1.0, 2.0],
            "wspd": [10.0, 12.0],
        }
    )
    weather = normalize_weather_frame(raw, "PJME")
    assert {"series_id", "timestamp", "temp_c", "wspd_kmh"}.issubset(weather.columns)


def test_build_weather_observed_feature_frame_joins_weather() -> None:
    panel = pd.DataFrame(
        {
            "series_id": ["PJME", "PJME"],
            "timestamp": pd.date_range("2020-01-01", periods=2, freq="h"),
            "load_mw": [100.0, 110.0],
            "load_mw_observed": [100.0, 110.0],
            "is_missing_load": [False, False],
        }
    )
    weather = pd.DataFrame(
        {
            "series_id": ["PJME", "PJME"],
            "timestamp": pd.date_range("2020-01-01", periods=2, freq="h"),
            "temp_c": [3.0, 4.0],
        }
    )
    merged = join_weather(panel, weather)
    assert merged["temp_c"].tolist() == [3.0, 4.0]
    features = build_feature_frame(panel, weather, feature_set="weather_observed")
    assert "temp_c" in features.columns


def test_fill_feature_nans_handles_all_null_snow() -> None:
    df = pd.DataFrame(
        {
            "series_id": ["PJME", "PJME"],
            "timestamp": pd.date_range("2020-01-01", periods=2, freq="h"),
            "load_mw": [1.0, 2.0],
            "snow_mm": [None, None],
            "temp_c": [10.0, None],
        }
    )
    out = fill_feature_nans(df)
    assert out["snow_mm"].tolist() == [0, 0]
    assert out["temp_c"].isna().sum() == 0
