from __future__ import annotations

import argparse
from pathlib import Path

from energy_benchmark.benchmark import run_benchmark
from energy_benchmark.config import ensure_configured_dirs, load_config, project_path
from energy_benchmark.data import prepare_energy_panel
from energy_benchmark.features import build_feature_frame
from energy_benchmark.io import write_dataframe
from energy_benchmark.report import build_report
from energy_benchmark.weather import prepare_weather


def prepare_data_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    ensure_configured_dirs(config)
    panel, manifest = prepare_energy_panel(config)
    weather, weather_manifest = prepare_weather(config, panel, refresh=args.refresh_weather)
    processed_dir = project_path(config, config["paths"]["processed_dir"])
    for feature_set in config["features"]["feature_sets"]:
        features = build_feature_frame(
            panel,
            weather,
            feature_set=feature_set,
            configured_weather_columns=config.get("weather", {}).get("variables"),
        )
        write_dataframe(features, processed_dir / f"features_{feature_set}.parquet")
    print(
        "Prepared "
        f"{len(manifest['included_series'])} series, {len(panel):,} panel rows, "
        f"{weather_manifest['rows']:,} weather rows."
    )


def run_benchmark_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    ensure_configured_dirs(config)
    selected_models = _split_csv(args.models)
    selected_feature_sets = _split_csv(args.feature_sets)
    outputs = run_benchmark(
        config,
        smoke=args.smoke,
        append=args.append,
        selected_models=selected_models,
        selected_feature_sets=selected_feature_sets,
    )
    print("Benchmark complete:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


def build_report_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    ensure_configured_dirs(config)
    report_path = build_report(config)
    print(f"Report written to {report_path}")


def _split_csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Energy forecasting benchmark")
    parser.add_argument("--config", default=str(Path("config/default.yaml")), help="Path to YAML config.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-data", help="Prepare energy panel and weather features.")
    prepare.add_argument("--config", default=argparse.SUPPRESS, help="Path to YAML config.")
    prepare.add_argument("--refresh-weather", action="store_true", help="Refetch Meteostat weather cache.")
    prepare.set_defaults(func=prepare_data_command)

    benchmark = subparsers.add_parser("run-benchmark", help="Run rolling-origin benchmark.")
    benchmark.add_argument("--config", default=argparse.SUPPRESS, help="Path to YAML config.")
    benchmark.add_argument("--smoke", action="store_true", help="Use the small smoke-test benchmark config.")
    benchmark.add_argument("--append", action="store_true", help="Append new model outputs to existing result files.")
    benchmark.add_argument("--models", help="Comma-separated model adapter list.")
    benchmark.add_argument("--feature-sets", help="Comma-separated feature-set list.")
    benchmark.set_defaults(func=run_benchmark_command)

    report = subparsers.add_parser("build-report", help="Build the HTML technical report.")
    report.add_argument("--config", default=argparse.SUPPRESS, help="Path to YAML config.")
    report.set_defaults(func=build_report_command)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
