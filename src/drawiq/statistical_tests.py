"""Statistical tests for historical Pick 3 draws."""

from dataclasses import dataclass
from itertools import combinations
from math import sqrt

import pandas as pd
from scipy.stats import chi2_contingency, chisquare

from drawiq.analysis import (
    overall_digit_frequency,
    positional_digit_frequency,
    winning_number_frequency,
)
from drawiq.validation import DIGIT_COLUMNS, validate_draws


@dataclass(frozen=True)
class StatisticalTestResult:
    """Store the result of a statistical hypothesis test."""

    name: str
    statistic: float
    p_value: float
    degrees_of_freedom: int
    sample_size: int
    effect_size: float


def _uniformity_test(
    counts: pd.Series,
    name: str,
) -> StatisticalTestResult:
    """Compare observed counts against a uniform distribution."""
    sample_size = int(counts.sum())
    categories = len(counts)

    if categories < 2:
        raise ValueError("At least two categories are required.")

    expected_count = sample_size / categories

    if expected_count < 5:
        raise ValueError("Expected frequency must be at least five per category.")

    expected = [expected_count] * categories
    result = chisquare(counts.to_numpy(), f_exp=expected)

    return StatisticalTestResult(
        name=name,
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        degrees_of_freedom=categories - 1,
        sample_size=sample_size,
        effect_size=sqrt(float(result.statistic) / sample_size),
    )


def test_overall_digit_uniformity(
    df: pd.DataFrame,
) -> StatisticalTestResult:
    """Test uniformity across all digit observations."""
    validate_draws(df)
    counts = overall_digit_frequency(df)["count"]
    return _uniformity_test(counts, "overall_digit_uniformity")


def test_positional_digit_uniformity(
    df: pd.DataFrame,
) -> list[StatisticalTestResult]:
    """Test digit uniformity separately for each position."""
    validate_draws(df)
    frequencies = positional_digit_frequency(df)

    return [
        _uniformity_test(
            frequencies[column],
            f"{column}_uniformity",
        )
        for column in DIGIT_COLUMNS
    ]


def test_winning_number_uniformity(
    df: pd.DataFrame,
) -> StatisticalTestResult:
    """Test uniformity across all possible Pick 3 outcomes."""
    validate_draws(df)
    counts = winning_number_frequency(df)["count"]
    return _uniformity_test(counts, "winning_number_uniformity")


def _independence_test(
    table: pd.DataFrame,
    name: str,
) -> StatisticalTestResult:
    """Test independence between two categorical variables."""
    table = table.loc[
        table.sum(axis=1) > 0,
        table.sum(axis=0) > 0,
    ]

    rows, columns = table.shape

    if rows < 2 or columns < 2:
        raise ValueError("At least two categories per variable are required.")

    result = chi2_contingency(
        table.to_numpy(),
        correction=False,
    )

    if (result.expected_freq < 5).any():
        raise ValueError("Expected contingency frequencies must be at least five.")

    sample_size = int(table.to_numpy().sum())
    denominator = sample_size * min(rows - 1, columns - 1)

    return StatisticalTestResult(
        name=name,
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        degrees_of_freedom=int(result.dof),
        sample_size=sample_size,
        effect_size=sqrt(float(result.statistic) / denominator),
    )


def test_positional_independence(
    df: pd.DataFrame,
) -> list[StatisticalTestResult]:
    """Test pairwise independence between digit positions."""
    validate_draws(df)
    results = []

    for first, second in combinations(DIGIT_COLUMNS, 2):
        table = pd.crosstab(df[first], df[second])

        results.append(
            _independence_test(
                table,
                f"{first}_vs_{second}",
            )
        )

    return results


def test_session_independence(
    df: pd.DataFrame,
) -> list[StatisticalTestResult]:
    """Test whether digit distributions differ by draw session."""
    validate_draws(df)
    results = []

    for column in DIGIT_COLUMNS:
        table = pd.crosstab(
            df["draw_session"],
            df[column],
        )

        results.append(
            _independence_test(
                table,
                f"session_vs_{column}",
            )
        )

    return results
