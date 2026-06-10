from __future__ import annotations

import pandas as pd

from energy_benchmark.data import (
    common_overlap,
    find_load_column,
    normalize_energy_frame,
    regularize_hourly,
    select_overlapping_panel,
    series_id_from_filename,
)


def test_series_id_from_filename_strips_hourly_suffix() -> None:
    assert series_id_from_filename("PJME_hourly.csv") == "PJME"
    assert series_id_from_filename("PJM_Load_hourly.csv") == "PJM_Load"


def test_normalize_energy_frame_infers_timestamp_and_load_column() -> None:
    raw = pd.DataFrame(
        {
            "Datetime": ["2020-01-01 00:00", "2020-01-01 01:00"],
            "PJME_MW": ["100", "110"],
        }
    )
    assert find_load_column(raw, "PJME") == "PJME_MW"
    normalized = normalize_energy_frame(raw, "PJME")
    assert list(normalized.columns) == ["series_id", "timestamp", "load_mw"]
    assert normalized["load_mw"].tolist() == [100, 110]


def test_regularize_hourly_deduplicates_and_fills_short_gaps() -> None:
    raw = pd.DataFrame(
        {
            "series_id": ["PJME", "PJME", "PJME"],
            "timestamp": pd.to_datetime(
                ["2020-01-01 00:00", "2020-01-01 00:00", "2020-01-01 02:00"]
            ),
            "load_mw": [100.0, 120.0, 130.0],
        }
    )
    hourly = regularize_hourly(raw, interpolation_limit_hours=3)
    assert len(hourly) == 3
    assert hourly.loc[0, "load_mw_observed"] == 110.0
    assert hourly.loc[1, "is_missing_load"]
    assert hourly.loc[1, "load_mw"] == 120.0


def test_common_overlap_uses_intersection_across_series() -> None:
    panel = pd.DataFrame(
        {
            "series_id": ["a", "a", "b", "b"],
            "timestamp": pd.to_datetime(
                ["2020-01-01", "2020-01-05", "2020-01-03", "2020-01-07"]
            ),
        }
    )
    start, end = common_overlap(panel)
    assert start == pd.Timestamp("2020-01-03")
    assert end == pd.Timestamp("2020-01-05")


def test_select_overlapping_panel_drops_early_ending_series() -> None:
    panel = pd.DataFrame(
        {
            "series_id": ["early", "early", "late", "late", "peer", "peer"],
            "timestamp": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-01-02",
                    "2020-01-04",
                    "2020-01-06",
                    "2020-01-03",
                    "2020-01-06",
                ]
            ),
            "load_mw": [1, 2, 3, 4, 5, 6],
        }
    )
    clipped, (start, end), dropped = select_overlapping_panel(panel)
    assert dropped[0]["series_id"] == "early"
    assert sorted(clipped["series_id"].unique()) == ["late", "peer"]
    assert start == pd.Timestamp("2020-01-04")
    assert end == pd.Timestamp("2020-01-06")
