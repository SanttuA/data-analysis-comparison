from __future__ import annotations

import html
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

from energy_benchmark.config import project_path
from energy_benchmark.io import read_dataframe, read_jsonl


FONT_FAMILY = ["Aptos", "Inter", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"]
TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}
COLOR_FAMILIES = {
    "blue": {"base": "#A3BEFA", "dark": "#2E4780", "light": "#CEDFFE", "xlight": "#EAF1FE"},
    "gold": {"base": "#FFE15B", "dark": "#736422", "light": "#FFEA8F", "xlight": "#FFF4C2"},
    "orange": {"base": "#F0986E", "dark": "#804126", "light": "#FFBDA1", "xlight": "#FFEDDE"},
    "olive": {"base": "#A3D576", "dark": "#386411", "light": "#BEEB96", "xlight": "#D8ECBD"},
    "pink": {"base": "#F390CA", "dark": "#8A3A6F", "light": "#F5BACC", "xlight": "#FCDAD6"},
}


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
            "axes.spines.top": False,
            "axes.spines.right": False,
        },
    )


def add_chart_header(fig: plt.Figure, ax: plt.Axes, title: str, subtitle: str) -> None:
    if not title or not subtitle:
        raise ValueError("Every report chart needs a title and subtitle.")
    ax.set_title("")
    fig.subplots_adjust(top=0.82)
    left = ax.get_position().x0
    fig.text(
        left,
        0.98,
        textwrap.fill(title, width=78, break_long_words=False),
        ha="left",
        va="top",
        fontsize=13,
        fontweight="semibold",
        color=TOKENS["ink"],
    )
    fig.text(
        left,
        0.91,
        textwrap.fill(subtitle, width=110, break_long_words=False),
        ha="left",
        va="top",
        fontsize=9,
        color=TOKENS["muted"],
    )
    sns.despine(ax=ax)


def _save(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=TOKENS["surface"])
    plt.close(fig)
    return path.name


def _load_results(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    results_dir = project_path(config, config["paths"]["results_dir"])
    metrics_path = results_dir / "metrics.parquet"
    forecasts_path = results_dir / "forecasts.parquet"
    metrics = read_dataframe(metrics_path) if metrics_path.exists() else pd.DataFrame()
    forecasts = read_dataframe(forecasts_path) if forecasts_path.exists() else pd.DataFrame()
    runs = read_jsonl(results_dir / "runs.jsonl")
    return metrics, forecasts, runs


def _aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    group_cols = ["model", "feature_set", "horizon_hours"]
    numeric = ["mae", "rmse", "wape", "smape", "mase"]
    return metrics.groupby(group_cols, as_index=False)[numeric].mean(numeric_only=True)


def _latest_run_records(runs: list[dict[str, Any]]) -> pd.DataFrame:
    run_df = pd.DataFrame(runs)
    if run_df.empty:
        return run_df
    key_cols = [
        col
        for col in ["model", "feature_set", "fold_id", "horizon_hours"]
        if col in run_df.columns
    ]
    if not key_cols:
        return run_df
    run_df = run_df.copy()
    run_df["_record_index"] = range(len(run_df))
    latest = (
        run_df.sort_values("_record_index")
        .groupby(key_cols, dropna=False, as_index=False)
        .tail(1)
        .drop(columns=["_record_index"])
    )
    return latest.reset_index(drop=True)


def _model_palette(models: pd.Series) -> dict[str, str]:
    colors = [COLOR_FAMILIES[name]["base"] for name in ["orange", "blue", "olive", "pink", "gold"]]
    unique_models = list(pd.Series(models).dropna().astype(str).unique())
    return {model: colors[index % len(colors)] for index, model in enumerate(unique_models)}


def make_charts(config: dict[str, Any], metrics: pd.DataFrame, runs: list[dict[str, Any]]) -> list[dict[str, str]]:
    use_chart_theme()
    report_dir = project_path(config, config["paths"]["reports_dir"])
    assets_dir = report_dir / "assets"
    charts: list[dict[str, str]] = []
    if metrics.empty:
        return charts

    aggregate = _aggregate_metrics(metrics)
    model_rank = (
        aggregate.groupby("model", as_index=False)["wape"].mean().sort_values("wape", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sns.barplot(
        data=model_rank,
        x="wape",
        y="model",
        ax=ax,
        color=COLOR_FAMILIES["orange"]["base"],
        edgecolor=COLOR_FAMILIES["orange"]["dark"],
        linewidth=1.0,
    )
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Mean WAPE")
    ax.set_ylabel("")
    add_chart_header(
        fig,
        ax,
        "Average error ranking by model",
        "Mean WAPE across configured series, folds, horizons, and feature sets; lower is better.",
    )
    charts.append(
        {
            "id": "model_rank",
            "title": "Average error ranking by model",
            "file": _save(fig, assets_dir / "model_rank.png"),
        }
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=metrics,
        x="wape",
        y="model",
        hue="feature_set",
        ax=ax,
        palette={
            "calendar_only": COLOR_FAMILIES["blue"]["base"],
            "weather_observed": COLOR_FAMILIES["olive"]["base"],
        },
    )
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("WAPE")
    ax.set_ylabel("")
    ax.legend(title="", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    add_chart_header(
        fig,
        ax,
        "Per-series error spread",
        "Distribution of WAPE across series and rolling origins, split by feature set.",
    )
    charts.append(
        {
            "id": "series_spread",
            "title": "Per-series error spread",
            "file": _save(fig, assets_dir / "series_spread.png"),
        }
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.lineplot(
        data=aggregate,
        x="horizon_hours",
        y="wape",
        hue="model",
        style="feature_set",
        markers=True,
        dashes=True,
        ax=ax,
        palette=_model_palette(aggregate["model"]),
    )
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Forecast horizon in hours")
    ax.set_ylabel("Mean WAPE")
    sns.move_legend(ax, "center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    add_chart_header(
        fig,
        ax,
        "Horizon sensitivity",
        "Mean WAPE by forecast horizon and feature set; lower lines indicate stronger multi-step forecasts.",
    )
    charts.append(
        {
            "id": "horizon_sensitivity",
            "title": "Horizon sensitivity",
            "file": _save(fig, assets_dir / "horizon_sensitivity.png"),
        }
    )

    feature_levels = set(aggregate["feature_set"].dropna())
    if {"calendar_only", "weather_observed"}.issubset(feature_levels):
        pivot = aggregate.pivot_table(
            index=["model", "horizon_hours"],
            columns="feature_set",
            values="wape",
            aggfunc="mean",
        ).reset_index()
        pivot = pivot.dropna(subset=["calendar_only", "weather_observed"])
        if not pivot.empty:
            pivot["weather_delta_wape"] = pivot["weather_observed"] - pivot["calendar_only"]
            pivot["label"] = pivot["model"] + " h" + pivot["horizon_hours"].astype(str)
            fig, ax = plt.subplots(figsize=(9, 4.8))
            colors = [
                COLOR_FAMILIES["olive"]["base"] if value < 0 else COLOR_FAMILIES["orange"]["base"]
                for value in pivot["weather_delta_wape"]
            ]
            edges = [
                COLOR_FAMILIES["olive"]["dark"] if value < 0 else COLOR_FAMILIES["orange"]["dark"]
                for value in pivot["weather_delta_wape"]
            ]
            bars = ax.barh(pivot["label"], pivot["weather_delta_wape"], color=colors, edgecolor=edges)
            for bar, value in zip(bars, pivot["weather_delta_wape"]):
                ax.text(
                    value,
                    bar.get_y() + bar.get_height() / 2,
                    f" {value:+.1%}",
                    va="center",
                    ha="left" if value >= 0 else "right",
                    fontsize=8,
                    color=TOKENS["ink"],
                )
            ax.axvline(0, color=TOKENS["ink"], linewidth=1.0)
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.set_xlabel("Observed-weather WAPE minus calendar-only WAPE")
            ax.set_ylabel("")
            add_chart_header(
                fig,
                ax,
                "Observed weather impact",
                "Negative values mean historical Meteostat covariates improved WAPE in this oracle-style scenario.",
            )
            charts.append(
                {
                    "id": "weather_impact",
                    "title": "Observed weather impact",
                    "file": _save(fig, assets_dir / "weather_impact.png"),
                }
            )

    run_df = _latest_run_records(runs)
    if not run_df.empty and "duration_seconds" in run_df.columns:
        runtime = (
            run_df.loc[run_df["status"] == "success"]
            .groupby("model", as_index=False)["duration_seconds"]
            .mean()
            .sort_values("duration_seconds")
        )
        if not runtime.empty:
            fig, ax = plt.subplots(figsize=(8, 4.4))
            sns.barplot(
                data=runtime,
                x="duration_seconds",
                y="model",
                ax=ax,
                color=COLOR_FAMILIES["gold"]["base"],
                edgecolor=COLOR_FAMILIES["gold"]["dark"],
                linewidth=1.0,
            )
            ax.set_xlabel("Mean seconds per model-feature-fold run")
            ax.set_ylabel("")
            add_chart_header(
                fig,
                ax,
                "Runtime by model path",
                "Average wall-clock duration for successful benchmark runs on this machine.",
            )
            charts.append(
                {
                    "id": "runtime",
                    "title": "Runtime by model path",
                    "file": _save(fig, assets_dir / "runtime.png"),
                }
            )
    return charts


def _best_summary(metrics: pd.DataFrame) -> str:
    if metrics.empty:
        return "No successful forecast metrics were available when this report was rendered."
    aggregate = _aggregate_metrics(metrics)
    best = aggregate.sort_values("wape").iloc[0]
    return (
        f"Best average WAPE in the current run is {best['wape']:.2%} from "
        f"{best['model']} on {best['feature_set']} at the {int(best['horizon_hours'])}-hour horizon."
    )


def build_report(config: dict[str, Any]) -> Path:
    metrics, forecasts, runs = _load_results(config)
    charts = make_charts(config, metrics, runs)
    report_dir = project_path(config, config["paths"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "report.html"
    source_links = config.get("report", {}).get("source_links", {})
    run_df = pd.DataFrame(runs)
    latest_runs = _latest_run_records(runs)
    failures = latest_runs.loc[latest_runs["status"] != "success"] if not latest_runs.empty else pd.DataFrame()
    historical_failures = run_df.loc[run_df["status"] != "success"] if not run_df.empty else pd.DataFrame()

    chart_blocks = []
    for chart in charts:
        chart_blocks.append(
            f"""
            <section class="evidence">
              <h3>{html.escape(chart["title"])}</h3>
              <p>{_chart_interpretation(chart["id"])}</p>
              <img src="assets/{html.escape(chart["file"])}" alt="{html.escape(chart["title"])}">
            </section>
            """
        )

    if not chart_blocks:
        chart_blocks.append(
            """
            <section class="evidence">
              <h3>No chart evidence yet</h3>
              <p>The report shell is ready, but no successful metrics were found. Run the smoke or full benchmark after placing raw CSV files under <code>data/raw/energy/</code>.</p>
            </section>
            """
        )

    failure_html = ""
    if not failures.empty:
        rows = []
        for _, row in failures.iterrows():
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(row.get('model', '')))}</td>"
                f"<td>{html.escape(str(row.get('feature_set', '')))}</td>"
                f"<td>{html.escape(str(row.get('fold_id', '')))}</td>"
                f"<td>{html.escape(str(row.get('status', '')))}</td>"
                f"<td>{html.escape(str(row.get('error', '')))}</td>"
                "</tr>"
            )
        failure_html = (
            "<table><thead><tr><th>Model</th><th>Feature set</th><th>Fold</th>"
            "<th>Status</th><th>Error</th></tr></thead><tbody>"
            + "\n".join(rows[:50])
            + "</tbody></table>"
        )
    else:
        if not historical_failures.empty:
            failure_html = (
                "<p>No current model failures remain after append reruns. "
                "Earlier failed attempts are still preserved in "
                "<code>results/runs.jsonl</code> for provenance.</p>"
            )
        else:
            failure_html = "<p>No model failures were recorded in <code>results/runs.jsonl</code>.</p>"

    sources_html = "\n".join(
        f'<li><a href="{html.escape(url)}">{html.escape(name)}</a></li>'
        for name, url in source_links.items()
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(config.get("report", {}).get("title", "Energy Forecasting Tool Benchmark"))}</title>
  <style>
    :root {{
      --surface: #FCFCFD;
      --panel: #FFFFFF;
      --ink: #1F2430;
      --muted: #6F768A;
      --line: #E6E8F0;
      --accent: #F0986E;
    }}
    body {{
      margin: 0;
      font-family: Inter, Segoe UI, DejaVu Sans, Arial, sans-serif;
      color: var(--ink);
      background: var(--surface);
      line-height: 1.55;
    }}
    main {{
      max-width: 1040px;
      margin: 0 auto;
      padding: 40px 24px 72px;
    }}
    h1 {{ font-size: 34px; line-height: 1.12; margin: 0 0 20px; }}
    h2 {{ font-size: 22px; margin: 42px 0 12px; }}
    h3 {{ font-size: 17px; margin: 24px 0 8px; }}
    p, li {{ font-size: 15px; }}
    .summary {{
      border-top: 4px solid var(--accent);
      background: var(--panel);
      padding: 20px 22px;
      margin: 24px 0 28px;
      box-shadow: 0 1px 0 var(--line);
    }}
    .evidence {{
      margin: 28px 0 36px;
      padding-bottom: 28px;
      border-bottom: 1px solid var(--line);
    }}
    img {{
      max-width: 100%;
      height: auto;
      display: block;
      margin: 14px 0 0;
      border: 1px solid var(--line);
    }}
    code {{
      background: #F4F5F7;
      padding: 2px 5px;
      border-radius: 4px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      margin: 14px 0;
    }}
    th, td {{
      text-align: left;
      border-bottom: 1px solid var(--line);
      padding: 8px;
      vertical-align: top;
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    .muted {{ color: var(--muted); }}
  </style>
</head>
<body>
<main>
  <h1>{html.escape(config.get("report", {}).get("title", "Energy Forecasting Tool Benchmark"))}</h1>

  <section class="summary">
    <h2>Technical Summary</h2>
    <p><strong>{html.escape(_best_summary(metrics))}</strong></p>
    <p>This report compares forecasting model paths separately from the developer-tool layer. Prophet and LightGBM are exercised through Darts where possible, while Chronos-2 is treated as a zero-shot foundation model path with a documented fallback to the official Chronos pipeline.</p>
    <p class="muted">Forecast rows: {len(forecasts):,}. Metric rows: {len(metrics):,}. Run records: {len(runs):,}.</p>
  </section>

  <h2>Key Findings With Visual Evidence</h2>
  {''.join(chart_blocks)}

  <h2>Scope, Data, And Metric Definitions</h2>
  <p>The benchmark uses the manually supplied Kaggle Hourly Energy Consumption CSVs that are enabled in <code>config/default.yaml</code>. Every included file is normalized to a panel grain of one row per <code>series_id</code> and hourly <code>timestamp</code>, then restricted to the common overlap across usable series.</p>
  <p>Primary accuracy metrics are MAE, RMSE, WAPE, sMAPE, and MASE. WAPE is used as the lead comparison metric because it is scale-aware across load zones while staying easy to interpret.</p>
  <p>The <code>weather_observed</code> feature set uses historical Meteostat values during validation windows. Treat it as an oracle-style scenario until production weather forecasts are substituted.</p>

  <h2>Methodology</h2>
  <p>Evaluation uses rolling-origin backtests with horizons and fold spacing from the config file. The seasonal naive baseline uses same-hour-last-week when available. Optional model dependencies are loaded lazily so missing model packages are recorded as benchmark failures instead of blocking the full run.</p>

  <h2>Limitations, Uncertainty, And Robustness Checks</h2>
  <p>Chronos-2 can require model downloads and suitable local compute. If it is unavailable, the failure table below records the blocker. Observed weather is not a production-available future covariate by itself. For final conclusions, rerun the benchmark with the full model dependency group and enough rolling folds to cover multiple seasons.</p>
  {failure_html}

  <h2>Recommended Next Steps</h2>
  <ol>
    <li>Run the smoke benchmark after adding raw CSVs, then inspect failures before launching the full run.</li>
    <li>Install optional model dependencies and rerun the configured full benchmark.</li>
    <li>Add a production weather-forecast scenario if the goal is deployment guidance rather than offline model comparison.</li>
  </ol>

  <h2>Further Questions</h2>
  <p>The next useful checks are whether model rankings are stable across seasons, whether Chronos-2 benefits from longer context windows, and whether weather covariates help more on specific load zones or horizons.</p>

  <h2>Sources</h2>
  <ul>
    {sources_html}
  </ul>
</main>
</body>
</html>
"""
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path


def _chart_interpretation(chart_id: str) -> str:
    interpretations = {
        "model_rank": "Use this as the headline model-performance ranking. It averages across configured cuts, so inspect the spread and horizon views before treating it as final.",
        "series_spread": "This shows whether a model is consistently strong across zones or wins only on a narrow subset of series.",
        "horizon_sensitivity": "This separates short-horizon and week-ahead behavior, which can diverge materially for energy demand.",
        "weather_impact": "This quantifies the offline value of observed weather covariates; negative bars indicate lower error with weather.",
        "runtime": "This frames operational cost and developer feedback-cycle speed, separate from forecast accuracy.",
    }
    return interpretations.get(chart_id, "This chart supports the benchmark evidence path.")
