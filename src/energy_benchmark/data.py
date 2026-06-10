from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from energy_benchmark.config import project_path
from energy_benchmark.io import write_dataframe, write_json


TIMESTAMP_CANDIDATES = ("Datetime", "datetime", "timestamp", "date", "time", "ds")


@dataclass(frozen=True)
class EnergyFile:
    path: Path
    series_id: str
    include: bool
    reason: str


def series_id_from_filename(path: str | Path) -> str:
    stem = Path(path).stem
    if stem.endswith("_hourly"):
        stem = stem[: -len("_hourly")]
    return stem


def find_timestamp_column(df: pd.DataFrame) -> str:
    for candidate in TIMESTAMP_CANDIDATES:
        if candidate in df.columns:
            return candidate
    for column in df.columns:
        lower = str(column).lower()
        if "date" in lower or "time" in lower:
            return str(column)
    raise ValueError("Could not find a timestamp column in energy CSV.")


def find_load_column(df: pd.DataFrame, series_id: str) -> str:
    exact_candidates = (f"{series_id}_MW", f"{series_id}_mw", "load_mw", "y", "target")
    for candidate in exact_candidates:
        if candidate in df.columns:
            return candidate

    mw_columns = [column for column in df.columns if str(column).lower().endswith("_mw")]
    if len(mw_columns) == 1:
        return str(mw_columns[0])
    if len(mw_columns) > 1:
        for column in mw_columns:
            if series_id.lower() in str(column).lower():
                return str(column)

    timestamp_col = find_timestamp_column(df)
    numeric_candidates = []
    for column in df.columns:
        if column == timestamp_col:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.notna().sum() > 0:
            numeric_candidates.append(str(column))
    if len(numeric_candidates) == 1:
        return numeric_candidates[0]
    raise ValueError(f"Could not infer load column for series {series_id}.")


def normalize_energy_frame(raw: pd.DataFrame, series_id: str) -> pd.DataFrame:
    timestamp_col = find_timestamp_column(raw)
    load_col = find_load_column(raw, series_id)
    normalized = pd.DataFrame(
        {
            "series_id": series_id,
            "timestamp": pd.to_datetime(raw[timestamp_col], errors="coerce"),
            "load_mw": pd.to_numeric(raw[load_col], errors="coerce"),
        }
    )
    normalized = normalized.dropna(subset=["timestamp"]).sort_values("timestamp")
    normalized = normalized.groupby(["series_id", "timestamp"], as_index=False)["load_mw"].mean()
    return normalized


def regularize_hourly(
    df: pd.DataFrame,
    *,
    interpolation_limit_hours: int = 3,
) -> pd.DataFrame:
    if df["series_id"].nunique() != 1:
        raise ValueError("regularize_hourly expects one series at a time.")
    series_id = str(df["series_id"].iloc[0])
    indexed = (
        df.groupby("timestamp", as_index=True)["load_mw"]
        .mean()
        .sort_index()
    )
    if indexed.empty:
        raise ValueError(f"Series {series_id} has no valid observations.")

    full_index = pd.date_range(indexed.index.min(), indexed.index.max(), freq="h")
    observed = indexed.reindex(full_index)
    filled = observed.interpolate(
        method="time", limit=interpolation_limit_hours, limit_direction="both"
    )
    filled = filled.ffill().bfill()
    return pd.DataFrame(
        {
            "series_id": series_id,
            "timestamp": full_index,
            "load_mw_observed": observed.to_numpy(),
            "load_mw": filled.to_numpy(),
            "is_missing_load": observed.isna().to_numpy(),
        }
    )


def discover_energy_files(raw_dir: str | Path, config: dict[str, Any]) -> list[EnergyFile]:
    raw_path = Path(raw_dir)
    series_config = config.get("series_locations", {})
    include_unknown = bool(config.get("energy", {}).get("include_unknown_series", False))
    files: list[EnergyFile] = []
    for csv_path in sorted(raw_path.glob("*.csv")):
        series_id = series_id_from_filename(csv_path)
        configured = series_config.get(series_id)
        if configured is None:
            files.append(
                EnergyFile(
                    csv_path,
                    series_id,
                    include_unknown,
                    "unknown series included by config" if include_unknown else "unknown series",
                )
            )
            continue
        include = bool(configured.get("include", True)) and not bool(configured.get("aggregate", False))
        reason = "included" if include else "excluded aggregate or disabled series"
        files.append(EnergyFile(csv_path, series_id, include, reason))
    return files


def common_overlap(panel: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    bounds = panel.groupby("series_id")["timestamp"].agg(["min", "max"])
    start = bounds["min"].max()
    end = bounds["max"].min()
    if pd.isna(start) or pd.isna(end) or start >= end:
        raise ValueError("Included series do not have a usable common overlap period.")
    return pd.Timestamp(start), pd.Timestamp(end)


def select_overlapping_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp], list[dict[str, str]]]:
    """Keep the largest practical set of series with a non-empty shared time range."""
    working = panel.copy()
    dropped: list[dict[str, str]] = []
    while True:
        bounds = working.groupby("series_id")["timestamp"].agg(["min", "max"])
        start = bounds["min"].max()
        end = bounds["max"].min()
        if pd.notna(start) and pd.notna(end) and start < end:
            clipped = working.loc[
                (working["timestamp"] >= start) & (working["timestamp"] <= end)
            ].reset_index(drop=True)
            return clipped, (pd.Timestamp(start), pd.Timestamp(end)), dropped

        if len(bounds) <= 1:
            raise ValueError("No usable overlapping panel can be built from the included series.")

        latest_start = bounds["min"].max()
        early_enders = bounds.loc[bounds["max"] < latest_start].sort_values("max")
        if not early_enders.empty:
            series_id = str(early_enders.index[0])
            reason = (
                f"ends at {early_enders.iloc[0]['max']} before latest panel start "
                f"{latest_start}"
            )
        else:
            series_id = str(bounds["min"].idxmax())
            reason = "latest starting series prevents a shared overlap"

        dropped.append({"series_id": series_id, "reason": reason})
        working = working.loc[working["series_id"] != series_id].copy()


def prepare_energy_panel(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_dir = project_path(config, config["paths"]["raw_energy_dir"])
    files = discover_energy_files(raw_dir, config)
    included = [energy_file for energy_file in files if energy_file.include]
    if not included:
        raise FileNotFoundError(
            f"No included energy CSVs found in {raw_dir}. Place Kaggle hourly CSVs there first."
        )

    frames = []
    errors = []
    interpolation_limit = int(config.get("energy", {}).get("interpolation_limit_hours", 3))
    for energy_file in included:
        try:
            raw = pd.read_csv(energy_file.path)
            normalized = normalize_energy_frame(raw, energy_file.series_id)
            frames.append(
                regularize_hourly(
                    normalized,
                    interpolation_limit_hours=interpolation_limit,
                )
            )
        except Exception as exc:
            errors.append({"series_id": energy_file.series_id, "path": str(energy_file.path), "error": str(exc)})

    if not frames:
        raise ValueError(f"All included energy CSVs failed to parse: {errors}")

    panel = pd.concat(frames, ignore_index=True).sort_values(["series_id", "timestamp"])
    panel, (overlap_start, overlap_end), overlap_exclusions = select_overlapping_panel(panel)

    manifest = {
        "raw_energy_dir": str(raw_dir),
        "included_series": sorted(panel["series_id"].unique().tolist()),
        "overlap_exclusions": overlap_exclusions,
        "excluded_files": [
            {
                "series_id": item.series_id,
                "path": str(item.path),
                "reason": item.reason,
            }
            for item in files
            if not item.include
        ],
        "parse_errors": errors,
        "common_start": overlap_start.isoformat(),
        "common_end": overlap_end.isoformat(),
        "rows": int(len(panel)),
    }

    processed_dir = project_path(config, config["paths"]["processed_dir"])
    write_dataframe(panel, processed_dir / "panel.parquet")
    write_json(manifest, processed_dir / "source_manifest.json")
    return panel, manifest
