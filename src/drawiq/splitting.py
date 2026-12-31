"""Create chronological partitions for supervised learning."""

from dataclasses import dataclass

import pandas as pd


@dataclass
class DatasetPartition:
    """Features and targets belonging to one partition."""

    X: pd.DataFrame
    y: pd.DataFrame


@dataclass
class DatasetSplit:
    """Chronologically separated dataset partitions."""

    train: DatasetPartition
    validation: DatasetPartition
    test: DatasetPartition


def chronological_split(
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> DatasetSplit:
    """Split aligned features and targets without shuffling."""

    if not X.index.equals(y.index):
        raise ValueError("Features and targets are not aligned.")

    if not X.index.is_unique:
        raise ValueError("Draw slots must be unique.")

    if not X.index.is_monotonic_increasing:
        raise ValueError("Draw slots must be chronological.")

    if not 0 < train_fraction < 1:
        raise ValueError("Invalid training fraction.")

    if not 0 < validation_fraction < 1:
        raise ValueError("Invalid validation fraction.")

    if train_fraction + validation_fraction >= 1:
        raise ValueError("Fractions must leave a test partition.")

    n = len(X)

    train_end = int(n * train_fraction)
    validation_end = train_end + int(n * validation_fraction)

    if not 0 < train_end < validation_end < n:
        raise ValueError("Dataset is too small for these fractions.")

    return DatasetSplit(
        train=DatasetPartition(
            X.iloc[:train_end].copy(),
            y.iloc[:train_end].copy(),
        ),
        validation=DatasetPartition(
            X.iloc[train_end:validation_end].copy(),
            y.iloc[train_end:validation_end].copy(),
        ),
        test=DatasetPartition(
            X.iloc[validation_end:].copy(),
            y.iloc[validation_end:].copy(),
        ),
    )
