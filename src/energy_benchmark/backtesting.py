from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class Fold:
    fold_id: str
    origin: pd.Timestamp
    horizon_hours: int

    @property
    def end(self) -> pd.Timestamp:
        return self.origin + pd.Timedelta(hours=self.horizon_hours)


def generate_origins(
    timestamps: Iterable[pd.Timestamp],
    *,
    max_horizon_hours: int,
    n_folds: int,
    fold_spacing_hours: int,
    min_train_hours: int,
) -> list[pd.Timestamp]:
    index = pd.DatetimeIndex(pd.to_datetime(list(timestamps))).sort_values().unique()
    if len(index) == 0:
        raise ValueError("Cannot generate folds from an empty timestamp index.")

    start = pd.Timestamp(index.min())
    end = pd.Timestamp(index.max())
    latest_origin = end - pd.Timedelta(hours=max_horizon_hours)
    earliest_origin = start + pd.Timedelta(hours=min_train_hours)
    if latest_origin < earliest_origin:
        raise ValueError(
            "Not enough history for the requested horizon and min_train_hours. "
            f"Earliest feasible origin is {earliest_origin}, latest is {latest_origin}."
        )

    origins = []
    for i in range(n_folds):
        candidate = latest_origin - pd.Timedelta(hours=fold_spacing_hours * (n_folds - 1 - i))
        if candidate >= earliest_origin:
            origins.append(candidate)
    if not origins:
        origins = [latest_origin]
    return origins


def make_folds(
    timestamps: Iterable[pd.Timestamp],
    *,
    horizons_hours: list[int],
    n_folds: int,
    fold_spacing_hours: int,
    min_train_hours: int,
) -> list[Fold]:
    origins = generate_origins(
        timestamps,
        max_horizon_hours=max(horizons_hours),
        n_folds=n_folds,
        fold_spacing_hours=fold_spacing_hours,
        min_train_hours=min_train_hours,
    )
    folds = []
    for origin_idx, origin in enumerate(origins, start=1):
        for horizon in horizons_hours:
            folds.append(Fold(f"fold_{origin_idx:02d}_h{horizon}", origin, int(horizon)))
    return folds


def train_test_split_for_fold(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df.loc[df["timestamp"] <= fold.origin].copy()
    test = df.loc[(df["timestamp"] > fold.origin) & (df["timestamp"] <= fold.end)].copy()
    return train, test

