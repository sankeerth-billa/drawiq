"""Multiple-testing correction for statistical experiments."""

from collections.abc import Sequence

import numpy as np


def holm_adjust(
    p_values: Sequence[float],
) -> np.ndarray:
    """Adjust p-values using the Holm-Bonferroni method."""
    values = np.asarray(p_values, dtype=float)

    if values.ndim != 1:
        raise ValueError("P-values must be one-dimensional.")

    if not np.isfinite(values).all():
        raise ValueError("P-values must be finite.")

    if ((values < 0) | (values > 1)).any():
        raise ValueError("P-values must be between zero and one.")

    count = len(values)

    if count == 0:
        return values.copy()

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]

    factors = count - np.arange(count)

    adjusted = sorted_values * factors
    adjusted = np.maximum.accumulate(adjusted)
    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty_like(adjusted)
    result[order] = adjusted

    return result
