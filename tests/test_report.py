from __future__ import annotations

import json

import pandas as pd

from energy_benchmark.io import write_dataframe
from energy_benchmark.report import build_report


def test_build_report_creates_html_and_png(tmp_path) -> None:
    config = {
        "_project_root": str(tmp_path),
        "paths": {
            "results_dir": "results",
            "reports_dir": "reports",
        },
        "report": {
            "title": "Test Report",
            "source_links": {"Darts": "https://unit8co.github.io/darts/"},
        },
    }
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    metrics = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r1", "r1"],
            "model": ["seasonal_naive", "seasonal_naive", "darts_lightgbm", "darts_lightgbm"],
            "feature_set": ["calendar_only", "weather_observed", "calendar_only", "weather_observed"],
            "series_id": ["PJME"] * 4,
            "origin": [pd.Timestamp("2020-01-01")] * 4,
            "horizon_hours": [24, 24, 24, 24],
            "mae": [10, 9, 8, 7],
            "rmse": [12, 11, 9, 8],
            "wape": [0.10, 0.09, 0.08, 0.07],
            "smape": [0.11, 0.10, 0.09, 0.08],
            "mase": [1.2, 1.1, 0.9, 0.8],
        }
    )
    forecasts = pd.DataFrame(
        {
            "run_id": ["r1"],
            "model": ["seasonal_naive"],
            "feature_set": ["calendar_only"],
            "series_id": ["PJME"],
            "origin": [pd.Timestamp("2020-01-01")],
            "timestamp": [pd.Timestamp("2020-01-01 01:00")],
            "horizon_hours": [24],
            "y_pred": [1.0],
            "y_true": [1.1],
        }
    )
    write_dataframe(metrics, results_dir / "metrics.parquet")
    write_dataframe(forecasts, results_dir / "forecasts.parquet")
    with (results_dir / "runs.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"model": "seasonal_naive", "status": "success", "duration_seconds": 1.0}) + "\n")

    report_path = build_report(config)
    assert report_path.exists()
    assert "Technical Summary" in report_path.read_text(encoding="utf-8")
    assert list((tmp_path / "reports" / "assets").glob("*.png"))

