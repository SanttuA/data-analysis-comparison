# Energy Forecasting Tool Benchmark

This repository benchmarks four forecasting tool paths on Kaggle hourly energy load data enriched with Meteostat weather:

- Darts wrapper API for Prophet
- Darts wrapper API for LightGBM
- Amazon Chronos-2 zero-shot forecasting
- Seasonal naive baseline for calibration

The raw Kaggle data is intentionally manual. Place the Hourly Energy Consumption CSVs under `data/raw/energy/`, for example `PJME_hourly.csv`, `AEP_hourly.csv`, and related zone files.

## Setup

Install the core project dependencies:

```bash
uv sync --extra dev
```

Install model dependencies when you are ready to run the full benchmark:

```bash
uv sync --extra dev --extra models
```

The heavy model libraries are optional at import time. If a model dependency is missing, `run-benchmark` records the failure and continues with the remaining models.

## Commands

Prepare the panel data and Meteostat weather cache:

```bash
uv run energy-benchmark prepare-data --config config/default.yaml
```

Run a small smoke benchmark:

```bash
uv run energy-benchmark run-benchmark --config config/default.yaml --smoke
```

Run the configured benchmark:

```bash
uv run energy-benchmark run-benchmark --config config/default.yaml
```

Build the portable technical report:

```bash
uv run energy-benchmark build-report --config config/default.yaml
```

## Data Contract

Raw energy CSVs should contain one timestamp column, usually `Datetime`, and one load column, usually `<SERIES>_MW`. The pipeline normalizes every included CSV to:

- `series_id`
- `timestamp`
- `load_mw_observed`
- `load_mw`
- `is_missing_load`

The `weather_observed` feature set uses historical Meteostat weather for validation periods. It is an oracle-style scenario, not a production forecast unless future weather forecasts are substituted later.

## Outputs

- `data/processed/panel.parquet`: regularized hourly load panel.
- `data/processed/features_calendar_only.parquet`: load plus calendar covariates.
- `data/processed/features_weather_observed.parquet`: load plus calendar and observed weather covariates.
- `results/forecasts.parquet`: forecast-level outputs.
- `results/metrics.parquet`: per-series, per-origin metrics.
- `results/runs.jsonl`: run metadata, timings, dependency versions, and failures.
- `reports/report.html`: technical report with static PNG charts.

