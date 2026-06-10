from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from energy_benchmark.backtesting import Fold
from energy_benchmark.features import assert_no_target_leakage, feature_columns_for_set


class MissingDependencyError(RuntimeError):
    """Raised when an optional model dependency is not installed."""


@dataclass
class ForecastResult:
    forecasts: pd.DataFrame
    metadata: dict[str, Any]


class ForecastAdapter:
    name = "base"

    def forecast(
        self,
        *,
        run_id: str,
        panel: pd.DataFrame,
        features: pd.DataFrame,
        series_ids: list[str],
        fold: Fold,
        feature_set: str,
        config: dict[str, Any],
    ) -> ForecastResult:
        raise NotImplementedError


class SeasonalNaiveAdapter(ForecastAdapter):
    name = "seasonal_naive"

    def forecast(
        self,
        *,
        run_id: str,
        panel: pd.DataFrame,
        features: pd.DataFrame,
        series_ids: list[str],
        fold: Fold,
        feature_set: str,
        config: dict[str, Any],
    ) -> ForecastResult:
        del features
        period = int(config["models"]["seasonal_naive"].get("seasonality_hours", 168))
        rows = []
        for series_id in series_ids:
            history = panel.loc[
                (panel["series_id"] == series_id) & (panel["timestamp"] <= fold.origin),
                ["timestamp", "load_mw"],
            ].copy()
            history = history.set_index("timestamp")["load_mw"]
            fallback = float(history.iloc[-1])
            for step in range(1, fold.horizon_hours + 1):
                target_time = fold.origin + pd.Timedelta(hours=step)
                seasonal_time = target_time - pd.Timedelta(hours=period)
                pred = float(history.get(seasonal_time, fallback))
                rows.append(
                    {
                        "run_id": run_id,
                        "model": self.name,
                        "feature_set": feature_set,
                        "series_id": series_id,
                        "fold_id": fold.fold_id,
                        "origin": fold.origin,
                        "timestamp": target_time,
                        "horizon_hours": fold.horizon_hours,
                        "step": step,
                        "y_pred": pred,
                    }
                )
        return ForecastResult(pd.DataFrame(rows), {"seasonality_hours": period})


def _import_darts() -> Any:
    try:
        from darts import TimeSeries
    except Exception as exc:
        raise MissingDependencyError("Install Darts with `uv sync --extra models`.") from exc
    return TimeSeries


def _darts_series(df: pd.DataFrame, value_cols: str | list[str]) -> Any:
    TimeSeries = _import_darts()
    return TimeSeries.from_dataframe(
        df.sort_values("timestamp"),
        time_col="timestamp",
        value_cols=value_cols,
        fill_missing_dates=True,
        freq="h",
    )


def _darts_rows(
    *,
    prediction: Any,
    run_id: str,
    model_name: str,
    feature_set: str,
    series_id: str,
    fold: Fold,
) -> list[dict[str, Any]]:
    rows = []
    values = prediction.values(copy=False).reshape(-1)
    for step, (timestamp, value) in enumerate(zip(prediction.time_index, values), start=1):
        rows.append(
            {
                "run_id": run_id,
                "model": model_name,
                "feature_set": feature_set,
                "series_id": series_id,
                "fold_id": fold.fold_id,
                "origin": fold.origin,
                "timestamp": pd.Timestamp(timestamp),
                "horizon_hours": fold.horizon_hours,
                "step": step,
                "y_pred": float(value),
            }
        )
    return rows


class DartsProphetAdapter(ForecastAdapter):
    name = "darts_prophet"

    def forecast(
        self,
        *,
        run_id: str,
        panel: pd.DataFrame,
        features: pd.DataFrame,
        series_ids: list[str],
        fold: Fold,
        feature_set: str,
        config: dict[str, Any],
    ) -> ForecastResult:
        try:
            from darts.models import Prophet
        except Exception as exc:
            raise MissingDependencyError(
                "Install Darts and Prophet with `uv sync --extra models`."
            ) from exc

        model_config = config["models"].get("darts_prophet", {})
        changepoints = model_config.get("changepoint_prior_scale", [0.05])
        if isinstance(changepoints, list):
            changepoint_prior_scale = changepoints[min(1, len(changepoints) - 1)]
        else:
            changepoint_prior_scale = changepoints
        prophet_kwargs = {
            "changepoint_prior_scale": changepoint_prior_scale,
            "yearly_seasonality": model_config.get("yearly_seasonality", "auto"),
            "weekly_seasonality": model_config.get("weekly_seasonality", True),
            "daily_seasonality": model_config.get("daily_seasonality", True),
        }

        covariates = feature_columns_for_set(features, feature_set)
        assert_no_target_leakage(features, covariates)
        rows = []
        for series_id in series_ids:
            train = panel.loc[
                (panel["series_id"] == series_id) & (panel["timestamp"] <= fold.origin),
                ["timestamp", "load_mw"],
            ]
            series = _darts_series(train, "load_mw")
            covariate_series = None
            if covariates:
                cov_df = features.loc[
                    (features["series_id"] == series_id) & (features["timestamp"] <= fold.end),
                    ["timestamp", *covariates],
                ]
                covariate_series = _darts_series(cov_df, covariates)

            model = Prophet(**prophet_kwargs)
            fit_kwargs = {"future_covariates": covariate_series} if covariate_series is not None else {}
            model.fit(series, **fit_kwargs)
            pred_kwargs = {"future_covariates": covariate_series} if covariate_series is not None else {}
            prediction = model.predict(fold.horizon_hours, **pred_kwargs)
            rows.extend(
                _darts_rows(
                    prediction=prediction,
                    run_id=run_id,
                    model_name=self.name,
                    feature_set=feature_set,
                    series_id=series_id,
                    fold=fold,
                )
            )
        return ForecastResult(pd.DataFrame(rows), {"prophet_kwargs": prophet_kwargs})


class DartsLightGBMAdapter(ForecastAdapter):
    name = "darts_lightgbm"

    def forecast(
        self,
        *,
        run_id: str,
        panel: pd.DataFrame,
        features: pd.DataFrame,
        series_ids: list[str],
        fold: Fold,
        feature_set: str,
        config: dict[str, Any],
    ) -> ForecastResult:
        try:
            from darts.models import LightGBMModel
        except Exception as exc:
            raise MissingDependencyError(
                "Install Darts and LightGBM with `uv sync --extra models`."
            ) from exc

        model_config = config["models"].get("darts_lightgbm", {})
        covariates = feature_columns_for_set(features, feature_set)
        assert_no_target_leakage(features, covariates)

        series_list = []
        covariate_list = []
        retained_ids = []
        for series_id in series_ids:
            train = panel.loc[
                (panel["series_id"] == series_id) & (panel["timestamp"] <= fold.origin),
                ["timestamp", "load_mw"],
            ]
            if train.empty:
                continue
            series_list.append(_darts_series(train, "load_mw"))
            retained_ids.append(series_id)
            if covariates:
                cov_df = features.loc[
                    (features["series_id"] == series_id) & (features["timestamp"] <= fold.end),
                    ["timestamp", *covariates],
                ]
                covariate_list.append(_darts_series(cov_df, covariates))

        if not series_list:
            raise ValueError("No training series available for LightGBM.")

        tuning = model_config.get("tuning", {})
        model_kwargs = {
            "lags": model_config.get("lags", [-1, -24, -168]),
            "lags_future_covariates": model_config.get("lags_future_covariates", [0, 1, 24]),
            "output_chunk_length": int(model_config.get("output_chunk_length", min(24, fold.horizon_hours))),
            "random_state": int(model_config.get("random_state", 42)),
            "num_leaves": _first(tuning.get("num_leaves"), default=31),
            "learning_rate": _first(tuning.get("learning_rate"), default=0.05),
            "n_estimators": _first(tuning.get("n_estimators"), default=300),
        }
        model = LightGBMModel(**model_kwargs)
        fit_kwargs = {"future_covariates": covariate_list} if covariates else {}
        model.fit(series_list, **fit_kwargs)
        pred_kwargs = {"future_covariates": covariate_list} if covariates else {}
        predictions = model.predict(fold.horizon_hours, series=series_list, **pred_kwargs)
        if not isinstance(predictions, list):
            predictions = [predictions]

        rows = []
        for series_id, prediction in zip(retained_ids, predictions):
            rows.extend(
                _darts_rows(
                    prediction=prediction,
                    run_id=run_id,
                    model_name=self.name,
                    feature_set=feature_set,
                    series_id=series_id,
                    fold=fold,
                )
            )
        return ForecastResult(pd.DataFrame(rows), {"model_kwargs": model_kwargs})


class Chronos2Adapter(ForecastAdapter):
    name = "chronos2"

    def forecast(
        self,
        *,
        run_id: str,
        panel: pd.DataFrame,
        features: pd.DataFrame,
        series_ids: list[str],
        fold: Fold,
        feature_set: str,
        config: dict[str, Any],
    ) -> ForecastResult:
        try:
            return self._forecast_with_darts(
                run_id=run_id,
                panel=panel,
                features=features,
                series_ids=series_ids,
                fold=fold,
                feature_set=feature_set,
                config=config,
            )
        except MissingDependencyError:
            return self._forecast_with_chronos_pipeline(
                run_id=run_id,
                panel=panel,
                features=features,
                series_ids=series_ids,
                fold=fold,
                feature_set=feature_set,
                config=config,
            )
        except Exception:
            return self._forecast_with_chronos_pipeline(
                run_id=run_id,
                panel=panel,
                features=features,
                series_ids=series_ids,
                fold=fold,
                feature_set=feature_set,
                config=config,
            )

    def _forecast_with_darts(
        self,
        *,
        run_id: str,
        panel: pd.DataFrame,
        features: pd.DataFrame,
        series_ids: list[str],
        fold: Fold,
        feature_set: str,
        config: dict[str, Any],
    ) -> ForecastResult:
        try:
            from darts.models import Chronos2Model
        except Exception as exc:
            raise MissingDependencyError("Darts Chronos2Model is not available.") from exc

        model_config = config["models"].get("chronos2", {})
        covariates = feature_columns_for_set(features, feature_set)
        assert_no_target_leakage(features, covariates)
        rows = []
        for series_id in series_ids:
            train = panel.loc[
                (panel["series_id"] == series_id) & (panel["timestamp"] <= fold.origin),
                ["timestamp", "load_mw"],
            ]
            series = _darts_series(train, "load_mw")
            covariate_series = None
            if covariates:
                cov_df = features.loc[
                    (features["series_id"] == series_id) & (features["timestamp"] <= fold.end),
                    ["timestamp", *covariates],
                ]
                covariate_series = _darts_series(cov_df, covariates)
            model = Chronos2Model(model_name=model_config.get("model_id", "amazon/chronos-2"))
            pred_kwargs = {"future_covariates": covariate_series} if covariate_series is not None else {}
            prediction = model.predict(fold.horizon_hours, series=series, **pred_kwargs)
            rows.extend(
                _darts_rows(
                    prediction=prediction,
                    run_id=run_id,
                    model_name=self.name,
                    feature_set=feature_set,
                    series_id=series_id,
                    fold=fold,
                )
            )
        return ForecastResult(pd.DataFrame(rows), {"backend": "darts.Chronos2Model"})

    def _forecast_with_chronos_pipeline(
        self,
        *,
        run_id: str,
        panel: pd.DataFrame,
        features: pd.DataFrame,
        series_ids: list[str],
        fold: Fold,
        feature_set: str,
        config: dict[str, Any],
    ) -> ForecastResult:
        try:
            from chronos import Chronos2Pipeline
        except Exception as exc:
            raise MissingDependencyError(
                "Install chronos-forecasting with `uv sync --extra models`."
            ) from exc

        model_config = config["models"].get("chronos2", {})
        covariates = feature_columns_for_set(features, feature_set)
        assert_no_target_leakage(features, covariates)
        context = features.loc[
            (features["series_id"].isin(series_ids)) & (features["timestamp"] <= fold.origin)
        ].copy()
        future = features.loc[
            (features["series_id"].isin(series_ids))
            & (features["timestamp"] > fold.origin)
            & (features["timestamp"] <= fold.end)
        ].copy()

        context_df = context.rename(
            columns={"series_id": "id", "load_mw": "target"}
        )[["id", "timestamp", "target", *covariates]]
        future_df = future.rename(columns={"series_id": "id"})[["id", "timestamp", *covariates]]

        pipeline = Chronos2Pipeline.from_pretrained(
            model_config.get("model_id", "amazon/chronos-2"),
            device_map=model_config.get("device_map", "auto"),
        )
        quantiles = model_config.get("quantile_levels", [0.1, 0.5, 0.9])
        pred_df = pipeline.predict_df(
            context_df,
            future_df=future_df,
            prediction_length=fold.horizon_hours,
            quantile_levels=quantiles,
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )
        pred_df = pred_df.rename(columns={"id": "series_id", "predictions": "y_pred"})
        rows = []
        for _, row in pred_df.iterrows():
            output = {
                "run_id": run_id,
                "model": self.name,
                "feature_set": feature_set,
                "series_id": row["series_id"],
                "fold_id": fold.fold_id,
                "origin": fold.origin,
                "timestamp": pd.Timestamp(row["timestamp"]),
                "horizon_hours": fold.horizon_hours,
                "step": int((pd.Timestamp(row["timestamp"]) - fold.origin) / pd.Timedelta(hours=1)),
                "y_pred": float(row["y_pred"]),
            }
            for quantile in quantiles:
                column = str(quantile)
                if column in pred_df.columns:
                    output[f"q_{quantile:g}"] = float(row[column])
            rows.append(output)
        return ForecastResult(pd.DataFrame(rows), {"backend": "chronos.Chronos2Pipeline"})


def _first(value: Any, *, default: Any) -> Any:
    if isinstance(value, list):
        return value[0] if value else default
    if value is None:
        return default
    return value


def get_adapter(name: str) -> ForecastAdapter:
    adapters: dict[str, type[ForecastAdapter]] = {
        SeasonalNaiveAdapter.name: SeasonalNaiveAdapter,
        DartsProphetAdapter.name: DartsProphetAdapter,
        DartsLightGBMAdapter.name: DartsLightGBMAdapter,
        Chronos2Adapter.name: Chronos2Adapter,
    }
    if name not in adapters:
        raise ValueError(f"Unknown model adapter: {name}")
    return adapters[name]()

