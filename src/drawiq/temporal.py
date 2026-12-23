"""Temporal analysis of historical Pick 3 draws."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from drawiq.validation import DIGIT_COLUMNS, validate_draws


def build_draw_slots(df: pd.DataFrame) -> pd.DataFrame:
    """Assign chronological slots to scheduled daily draws."""
    validate_draws(df)

    if df["state"].nunique() != 1:
        raise ValueError("Temporal analysis requires one state at a time.")

    draws = df.copy()

    dates = draws["draw_date"].dt.normalize()
    start_date = dates.min()

    day_offsets = (dates - start_date).dt.days

    session_offsets = draws["draw_session"].map({"midday": 0, "evening": 1})

    draws["draw_slot"] = (day_offsets * 2 + session_offsets).astype(int)

    if draws["draw_slot"].duplicated().any():
        raise ValueError("Duplicate draw slots detected.")

    return draws.sort_values("draw_slot").reset_index(drop=True)


def _lag_indices(
    slots: np.ndarray,
    lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Find observation indices separated by an exact slot lag."""
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        raise ValueError("Lag must be a positive integer.")

    positions = {slot: index for index, slot in enumerate(slots)}

    current_indices = []
    previous_indices = []

    for index, slot in enumerate(slots):
        previous_slot = int(slot) - lag

        if previous_slot in positions:
            current_indices.append(index)
            previous_indices.append(positions[previous_slot])

    return (
        np.asarray(current_indices, dtype=int),
        np.asarray(previous_indices, dtype=int),
    )


def build_lagged_pairs(
    df: pd.DataFrame,
    column: str,
    lag: int,
) -> pd.DataFrame:
    """Pair observations separated by an exact draw-slot lag."""
    if column not in DIGIT_COLUMNS:
        raise ValueError("Invalid digit column.")

    draws = build_draw_slots(df)

    slots = draws["draw_slot"].to_numpy()
    values = draws[column].to_numpy()

    current, previous = _lag_indices(slots, lag)

    return pd.DataFrame(
        {
            "draw_slot": slots[current],
            "current_value": values[current],
            "lagged_value": values[previous],
        }
    )


@dataclass(frozen=True)
class AutocorrelationResult:
    """Store a lagged correlation and permutation test result."""

    name: str
    digit_position: str
    lag: int
    correlation: float
    p_value: float
    sample_size: int
    permutations: int


def _correlation(
    first: np.ndarray,
    second: np.ndarray,
    allow_constant: bool = False,
) -> float:
    """Calculate Pearson correlation between two arrays."""
    first = first - first.mean()
    second = second - second.mean()

    denominator = np.linalg.norm(first) * np.linalg.norm(second)

    if denominator == 0:
        if allow_constant:
            return 0.0

        raise ValueError("Correlation requires nonconstant values.")

    return float(np.dot(first, second) / denominator)


def calculate_autocorrelation(
    df: pd.DataFrame,
    column: str,
    lag: int,
    permutations: int = 999,
    seed: int = 42,
) -> AutocorrelationResult:
    """Estimate lagged correlation and permutation significance."""
    if column not in DIGIT_COLUMNS:
        raise ValueError("Invalid digit column.")

    if (
        isinstance(permutations, bool)
        or not isinstance(permutations, int)
        or permutations < 1
    ):
        raise ValueError("Permutations must be a positive integer.")

    draws = build_draw_slots(df)

    slots = draws["draw_slot"].to_numpy()
    values = draws[column].to_numpy(dtype=float)

    current_indices, previous_indices = _lag_indices(
        slots,
        lag,
    )

    if len(current_indices) < 3:
        raise ValueError("Insufficient lagged observations.")

    observed = _correlation(
        values[current_indices],
        values[previous_indices],
    )

    rng = np.random.default_rng(seed)
    extreme = 0

    for _ in range(permutations):
        shuffled = rng.permutation(values)

        simulated = _correlation(
            shuffled[current_indices],
            shuffled[previous_indices],
            allow_constant=True,
        )

        if abs(simulated) >= abs(observed):
            extreme += 1

    p_value = (extreme + 1) / (permutations + 1)

    return AutocorrelationResult(
        name=f"{column}_lag_{lag}",
        digit_position=column,
        lag=lag,
        correlation=observed,
        p_value=p_value,
        sample_size=len(current_indices),
        permutations=permutations,
    )


@dataclass(frozen=True)
class RunsTestResult:
    """Store a gap-aware runs test result."""

    name: str
    digit_position: str
    observed_runs: int
    expected_runs: float
    z_statistic: float
    p_value: float
    sample_size: int
    segments: int


def calculate_runs_test(
    df: pd.DataFrame,
    column: str,
) -> RunsTestResult:
    """Test binary digit ordering within contiguous draw segments."""
    if column not in DIGIT_COLUMNS:
        raise ValueError("Invalid digit column.")

    draws = build_draw_slots(df)

    segment_ids = draws["draw_slot"].diff().ne(1).cumsum()

    observed_runs = 0
    expected_runs = 0.0
    total_variance = 0.0

    for _, segment in draws.groupby(segment_ids):
        values = (segment[column].to_numpy() >= 5).astype(int)

        n = len(values)
        n_high = int(values.sum())
        n_low = n - n_high

        runs = 1 + int(np.count_nonzero(np.diff(values)))
        observed_runs += runs

        expected_runs += 1 + (2 * n_low * n_high) / n

        if n > 1 and n_low > 0 and n_high > 0:
            product = 2 * n_low * n_high

            variance = product * (product - n) / (n**2 * (n - 1))

            total_variance += variance

    if total_variance <= 0:
        raise ValueError("Insufficient variation for runs testing.")

    z_statistic = (observed_runs - expected_runs) / np.sqrt(total_variance)

    p_value = 2 * norm.sf(abs(z_statistic))

    return RunsTestResult(
        name=f"{column}_runs",
        digit_position=column,
        observed_runs=observed_runs,
        expected_runs=float(expected_runs),
        z_statistic=float(z_statistic),
        p_value=float(p_value),
        sample_size=len(draws),
        segments=int(segment_ids.nunique()),
    )
