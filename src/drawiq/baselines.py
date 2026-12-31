"""Probability baselines for historical Pick 3 research."""

from numbers import Integral, Real

import numpy as np
import pandas as pd

from drawiq.metrics import DIGIT_TARGETS


def uniform_probabilities(
    n_observations: int,
) -> np.ndarray:
    """Return equal digit probabilities for every observation."""

    if (
        isinstance(n_observations, bool)
        or not isinstance(n_observations, Integral)
        or n_observations < 1
    ):
        raise ValueError("Number of observations must be a positive integer.")

    return np.full(
        (n_observations, 3, 10),
        0.1,
        dtype=float,
    )


def historical_frequency_probabilities(
    y_train: pd.DataFrame,
    n_observations: int,
    alpha: float = 1.0,
) -> np.ndarray:
    """Estimate fixed digit probabilities from training outcomes."""

    if (
        isinstance(n_observations, bool)
        or not isinstance(n_observations, Integral)
        or n_observations < 1
    ):
        raise ValueError("Number of observations must be a positive integer.")

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, Real)
        or not np.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("Smoothing parameter must be positive and finite.")

    missing = set(DIGIT_TARGETS) - set(y_train.columns)

    if missing:
        raise ValueError(f"Missing target columns: {sorted(missing)}")

    if y_train.empty:
        raise ValueError("Training targets must not be empty.")

    distributions = np.empty((3, 10), dtype=float)

    for position, column in enumerate(DIGIT_TARGETS):
        values = y_train[column]

        if not pd.api.types.is_integer_dtype(values):
            raise ValueError("Target digits must be integers.")

        if values.isna().any():
            raise ValueError("Target digits contain missing values.")

        if not values.between(0, 9).all():
            raise ValueError("Target digits must be between 0 and 9.")

        counts = np.bincount(
            values.to_numpy(dtype=int),
            minlength=10,
        )

        smoothed = counts + float(alpha)

        distributions[position] = smoothed / smoothed.sum()

    return np.repeat(
        distributions[np.newaxis, :, :],
        n_observations,
        axis=0,
    )
