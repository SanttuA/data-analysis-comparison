from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from energy_benchmark.config import project_path
from energy_benchmark.io import read_dataframe, write_dataframe, write_json


METEOSTAT_RENAMES = {
    "temp": "temp_c",
    "dwpt": "dwpt_c",
    "rhum": "rhum_pct",
    "prcp": "prcp_mm",
    "snow": "snow_mm",
    "wdir": "wdir_deg",
    "wspd": "wspd_kmh",
    "wpgt": "wpgt_kmh",
    "pres": "pres_hpa",
    "tsun": "tsun_min",
    "coco": "coco",
}


def normalize_weather_frame(raw: pd.DataFrame, series_id: str) -> pd.DataFrame:
    weather = raw.copy()
    if "time" in weather.columns and "timestamp" not in weather.columns:
        weather = weather.rename(columns={"time": "timestamp"})
    if "timestamp" not in weather.columns:
        weather = weather.reset_index().rename(columns={"time": "timestamp", "index": "timestamp"})
    weather = weather.rename(columns=METEOSTAT_RENAMES)
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], errors="coerce")
    weather = weather.dropna(subset=["timestamp"])
    weather["series_id"] = series_id
    keep = ["series_id", "timestamp"] + [
        column for column in METEOSTAT_RENAMES.values() if column in weather.columns
    ]
    weather = weather[keep].sort_values("timestamp")
    numeric_cols = [column for column in keep if column not in ("series_id", "timestamp", "coco")]
    for column in numeric_cols:
        weather[column] = pd.to_numeric(weather[column], errors="coerce")
    return weather


def fetch_meteostat_hourly(
    *,
    series_id: str,
    latitude: float,
    longitude: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    from meteostat import Hourly, Point

    point = Point(latitude, longitude)
    raw = Hourly(point, start.to_pydatetime(), end.to_pydatetime()).fetch()
    return normalize_weather_frame(raw, series_id)


def prepare_weather(
    config: dict[str, Any],
    panel: pd.DataFrame,
    *,
    refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache_dir = project_path(config, config["paths"]["weather_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    series_config = config.get("series_locations", {})
    start = pd.Timestamp(panel["timestamp"].min())
    end = pd.Timestamp(panel["timestamp"].max())
    frames = []
    failures = []

    for series_id in sorted(panel["series_id"].unique()):
        cache_path = cache_dir / f"{series_id}.parquet"
        if cache_path.exists() and not refresh:
            frames.append(read_dataframe(cache_path))
            continue

        location = series_config.get(series_id)
        if not location:
            failures.append({"series_id": series_id, "error": "missing location config"})
            continue

        try:
            weather = fetch_meteostat_hourly(
                series_id=series_id,
                latitude=float(location["latitude"]),
                longitude=float(location["longitude"]),
                start=start,
                end=end,
            )
            write_dataframe(weather, cache_path)
            frames.append(weather)
        except Exception as exc:
            failures.append({"series_id": series_id, "error": str(exc)})
            if cache_path.with_suffix(".csv").exists():
                frames.append(read_dataframe(cache_path.with_suffix(".csv")))

    if frames:
        weather_panel = pd.concat(frames, ignore_index=True).sort_values(["series_id", "timestamp"])
    else:
        weather_panel = pd.DataFrame(columns=["series_id", "timestamp"])

    metadata = {
        "provider": "Meteostat",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "series_count": int(panel["series_id"].nunique()),
        "rows": int(len(weather_panel)),
        "failures": failures,
        "oracle_note": "weather_observed uses historical observed weather in validation windows.",
    }
    write_json(metadata, cache_dir / "weather_manifest.json")
    return weather_panel, metadata


def join_weather(panel: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    if weather.empty:
        return panel.copy()
    merged = panel.merge(weather, on=["series_id", "timestamp"], how="left")
    weather_cols = [column for column in merged.columns if column.endswith(("_c", "_pct", "_mm", "_deg", "_kmh", "_hpa", "_min")) or column == "coco"]
    for column in weather_cols:
        if column == "coco":
            continue
        merged[column] = merged.groupby("series_id")[column].transform(
            lambda values: values.interpolate(limit_direction="both").ffill().bfill()
        )
    return merged

