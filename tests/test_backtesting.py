from __future__ import annotations

import pandas as pd

from energy_benchmark.backtesting import Fold, generate_origins, make_folds, train_test_split_for_fold


def test_generate_origins_respects_horizon_and_min_train() -> None:
    timestamps = pd.date_range("2020-01-01", periods=24 * 30, freq="h")
    origins = generate_origins(
        timestamps,
        max_horizon_hours=24,
        n_folds=2,
        fold_spacing_hours=24,
        min_train_hours=24 * 7,
    )
    assert len(origins) == 2
    assert origins[-1] + pd.Timedelta(hours=24) == timestamps.max()
    assert origins[0] < origins[1]


def test_make_folds_crosses_origins_and_horizons() -> None:
    timestamps = pd.date_range("2020-01-01", periods=24 * 30, freq="h")
    folds = make_folds(
        timestamps,
        horizons_hours=[24, 168],
        n_folds=2,
        fold_spacing_hours=24,
        min_train_hours=24 * 7,
    )
    assert [fold.horizon_hours for fold in folds] == [24, 168, 24, 168]
    assert folds[0].fold_id.startswith("fold_01")


def test_train_test_split_for_fold_uses_origin_boundary() -> None:
    df = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=10, freq="h")})
    fold = Fold("fold", pd.Timestamp("2020-01-01 04:00"), 3)
    train, test = train_test_split_for_fold(df, fold)
    assert train["timestamp"].max() == pd.Timestamp("2020-01-01 04:00")
    assert test["timestamp"].tolist() == list(pd.date_range("2020-01-01 05:00", periods=3, freq="h"))

