"""Assemble historical features and supervised learning targets."""

from collections.abc import Sequence

import pandas as pd

from drawiq.features import (
    DEFAULT_LAGS,
    DEFAULT_WINDOWS,
    build_calendar_features,
    build_lag_features,
    build_rolling_frequency_features,
    build_rolling_statistical_features,
)
from drawiq.targets import build_targets


def build_feature_matrix(
    df: pd.DataFrame,
    lags: Sequence[int] = DEFAULT_LAGS,
    windows: Sequence[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Combine feature groups using chronological draw slots."""
    groups = [
        build_calendar_features(df),
        build_lag_features(df, lags=lags),
        build_rolling_frequency_features(df, windows=windows),
        build_rolling_statistical_features(df, windows=windows),
    ]

    indexed = [group.set_index("draw_slot") for group in groups]

    reference_index = indexed[0].index

    for group in indexed:
        if not group.index.equals(reference_index):
            raise ValueError("Feature groups are not aligned.")

    features = pd.concat(
        indexed,
        axis=1,
        verify_integrity=True,
    )

    return features


def build_supervised_dataset(
    df: pd.DataFrame,
    lags: Sequence[int] = DEFAULT_LAGS,
    windows: Sequence[int] = DEFAULT_WINDOWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return aligned model features and target labels."""
    features = build_feature_matrix(
        df,
        lags=lags,
        windows=windows,
    )

    targets = build_targets(df).set_index("draw_slot")

    if not features.index.equals(targets.index):
        raise ValueError("Features and targets are not aligned.")

    if set(features.columns) & set(targets.columns):
        raise ValueError("Feature and target columns overlap.")

    return features, targets
