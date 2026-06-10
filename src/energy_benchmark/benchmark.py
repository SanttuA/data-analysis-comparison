from __future__ import annotations

import hashlib
import json
import platform
import time
import uuid
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from energy_benchmark.backtesting import make_folds
from energy_benchmark.config import project_path
from energy_benchmark.io import append_jsonl, read_dataframe, write_dataframe
from energy_benchmark.metrics import score_forecasts
from energy_benchmark.models import MissingDependencyError, get_adapter


def dependency_versions() -> dict[str, str | None]:
    packages = [
        "pandas",
        "numpy",
        "meteostat",
        "darts",
        "prophet",
        "lightgbm",
        "chronos-forecasting",
        "torch",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def config_hash(config: dict[str, Any]) -> str:
    public_config = {k: v for k, v in config.items() if not str(k).startswith("_")}
    payload = json.dumps(public_config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def load_processed_frame(config: dict[str, Any], name: str) -> pd.DataFrame:
    processed_dir = project_path(config, config["paths"]["processed_dir"])
    path = processed_dir / name
    if not path.exists() and path.suffix == ".parquet" and path.with_suffix(".csv").exists():
        path = path.with_suffix(".csv")
    if not path.exists():
        raise FileNotFoundError(f"Missing processed file: {path}. Run prepare-data first.")
    df = read_dataframe(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def attach_truth(predictions: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    truth = panel[["series_id", "timestamp", "load_mw"]].rename(columns={"load_mw": "y_true"})
    output = predictions.merge(truth, on=["series_id", "timestamp"], how="left")
    return output.dropna(subset=["y_true"]).reset_index(drop=True)


def run_benchmark(
    config: dict[str, Any],
    *,
    smoke: bool = False,
    append: bool = False,
    selected_models: list[str] | None = None,
    selected_feature_sets: list[str] | None = None,
) -> dict[str, Path]:
    panel = load_processed_frame(config, "panel.parquet")

    benchmark_config = config["benchmark"].copy()
    evaluation_config = config["evaluation"].copy()
    if smoke:
        smoke_config = benchmark_config.get("smoke", {})
        selected_models = selected_models or smoke_config.get("models")
        evaluation_config["horizons_hours"] = smoke_config.get(
            "horizons_hours", evaluation_config["horizons_hours"]
        )
        evaluation_config["n_folds"] = smoke_config.get("n_folds", 1)
        evaluation_config["fold_spacing_hours"] = smoke_config.get("fold_spacing_hours", 24)
        evaluation_config["min_train_hours"] = smoke_config.get("min_train_hours", 336)
        series_limit = int(smoke_config.get("series_limit", 2))
    else:
        series_limit = None

    models = selected_models or benchmark_config.get("models", [])
    feature_sets = selected_feature_sets or benchmark_config.get("feature_sets", [])
    series_ids = sorted(panel["series_id"].unique().tolist())
    if series_limit:
        series_ids = series_ids[:series_limit]
        panel = panel.loc[panel["series_id"].isin(series_ids)].copy()

    folds = make_folds(
        panel["timestamp"].drop_duplicates(),
        horizons_hours=[int(h) for h in evaluation_config["horizons_hours"]],
        n_folds=int(evaluation_config["n_folds"]),
        fold_spacing_hours=int(evaluation_config["fold_spacing_hours"]),
        min_train_hours=int(evaluation_config["min_train_hours"]),
    )

    results_dir = project_path(config, config["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_path = results_dir / "runs.jsonl"
    if not append:
        runs_path.write_text("", encoding="utf-8")
    run_id = f"{pd.Timestamp.utcnow().strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    all_forecasts = []

    for feature_set in feature_sets:
        feature_frame = load_processed_frame(config, f"features_{feature_set}.parquet")
        if series_limit:
            feature_frame = feature_frame.loc[feature_frame["series_id"].isin(series_ids)].copy()
        for model_name in models:
            adapter = get_adapter(model_name)
            for fold in folds:
                started = time.perf_counter()
                record: dict[str, Any] = {
                    "run_id": run_id,
                    "model": model_name,
                    "feature_set": feature_set,
                    "fold_id": fold.fold_id,
                    "origin": fold.origin,
                    "horizon_hours": fold.horizon_hours,
                    "status": "success",
                    "config_hash": config_hash(config),
                    "dependency_versions": dependency_versions(),
                    "system": {
                        "python": platform.python_version(),
                        "platform": platform.platform(),
                        "processor": platform.processor(),
                    },
                }
                try:
                    result = adapter.forecast(
                        run_id=run_id,
                        panel=panel,
                        features=feature_frame,
                        series_ids=series_ids,
                        fold=fold,
                        feature_set=feature_set,
                        config=config,
                    )
                    forecasts = attach_truth(result.forecasts, panel)
                    all_forecasts.append(forecasts)
                    record["metadata"] = result.metadata
                    record["rows"] = int(len(forecasts))
                except MissingDependencyError as exc:
                    record["status"] = "missing_dependency"
                    record["error"] = str(exc)
                    record["rows"] = 0
                except Exception as exc:
                    record["status"] = "failed"
                    record["error"] = str(exc)
                    record["rows"] = 0
                finally:
                    record["duration_seconds"] = round(time.perf_counter() - started, 4)
                    append_jsonl(record, runs_path)

    if all_forecasts:
        forecasts = pd.concat(all_forecasts, ignore_index=True)
    else:
        forecasts = pd.DataFrame()
    if append and not forecasts.empty:
        existing_forecasts_path = results_dir / "forecasts.parquet"
        if existing_forecasts_path.exists():
            existing = read_dataframe(existing_forecasts_path)
            forecasts = pd.concat([existing, forecasts], ignore_index=True)
    forecasts_path = write_dataframe(forecasts, results_dir / "forecasts.parquet")
    metrics = score_forecasts(
        forecasts,
        panel,
        seasonality_hours=int(config["evaluation"].get("seasonal_period_hours", 168)),
    )
    metrics_path = write_dataframe(metrics, results_dir / "metrics.parquet")
    return {"forecasts": forecasts_path, "metrics": metrics_path, "runs": runs_path}
