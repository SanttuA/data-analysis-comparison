from __future__ import annotations

import pandas as pd
import pytest

from energy_benchmark.metrics import mae, mase, rmse, score_forecasts, smape, wape


def test_point_metrics() -> None:
    y_true = [100, 120, 80]
    y_pred = [90, 110, 100]
    assert mae(y_true, y_pred) == pytest.approx(13.333333)
    assert rmse(y_true, y_pred) == pytest.approx(14.142135)
    assert wape(y_true, y_pred) == pytest.approx(40 / 300)
    assert smape(y_true, y_pred) > 0


def test_mase_uses_seasonal_training_scale() -> None:
    y_train = [10, 20, 12, 24]
    assert mase([14], [13], y_train, seasonality=2) == pytest.approx(1 / 3)


def test_score_forecasts_groups_by_run_model_series_horizon() -> None:
    panel = pd.DataFrame(
        {
            "series_id": ["PJME"] * 6,
            "timestamp": pd.date_range("2020-01-01", periods=6, freq="h"),
            "load_mw": [10, 11, 12, 13, 14, 15],
        }
    )
    forecasts = pd.DataFrame(
        {
            "run_id": ["r1", "r1"],
            "model": ["m", "m"],
            "feature_set": ["calendar_only", "calendar_only"],
            "series_id": ["PJME", "PJME"],
            "origin": [pd.Timestamp("2020-01-01 03:00")] * 2,
            "timestamp": pd.date_range("2020-01-01 04:00", periods=2, freq="h"),
            "horizon_hours": [2, 2],
            "y_true": [14, 15],
            "y_pred": [13, 15],
        }
    )
    scored = score_forecasts(forecasts, panel, seasonality_hours=1)
    assert len(scored) == 1
    assert scored.loc[0, "mae"] == 0.5

