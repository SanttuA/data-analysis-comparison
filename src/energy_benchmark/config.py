from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("config/default.yaml")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    project_root = config_path.parent.parent if config_path.parent.name == "config" else Path.cwd()
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(project_root.resolve())
    return config


def project_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(config["_project_root"]) / path).resolve()


def ensure_configured_dirs(config: dict[str, Any]) -> None:
    for key in ("processed_dir", "weather_cache_dir", "results_dir", "reports_dir"):
        project_path(config, config["paths"][key]).mkdir(parents=True, exist_ok=True)
    (project_path(config, config["paths"]["reports_dir"]) / "assets").mkdir(
        parents=True, exist_ok=True
    )

