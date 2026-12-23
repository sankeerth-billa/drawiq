"""Run the complete statistical analysis of Pick 3 draws."""

from dataclasses import asdict

import pandas as pd

from drawiq import statistical_tests
from drawiq.correction import holm_adjust
from drawiq.temporal import (
    calculate_autocorrelation,
    calculate_runs_test,
)
from drawiq.validation import DIGIT_COLUMNS, validate_draws

DEFAULT_LAGS = (1, 2, 7, 14, 30)
DEFAULT_ALPHA = 0.05
DEFAULT_PERMUTATIONS = 999
DEFAULT_SEED = 42


def run_statistical_analysis(
    df: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Execute statistical tests and adjust their p-values."""
    validate_draws(df)

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between zero and one.")

    records = []

    def add_result(result, category):
        record = asdict(result)
        record["category"] = category
        records.append(record)

    add_result(
        statistical_tests.test_overall_digit_uniformity(df),
        "uniformity",
    )

    for result in statistical_tests.test_positional_digit_uniformity(df):
        add_result(result, "uniformity")

    add_result(
        statistical_tests.test_winning_number_uniformity(df),
        "uniformity",
    )

    for result in statistical_tests.test_positional_independence(df):
        add_result(result, "positional_independence")

    for result in statistical_tests.test_session_independence(df):
        add_result(result, "session_independence")

    for column in DIGIT_COLUMNS:
        for lag in DEFAULT_LAGS:
            result = calculate_autocorrelation(
                df,
                column=column,
                lag=lag,
                permutations=permutations,
                seed=seed,
            )

            add_result(result, "autocorrelation")

    for column in DIGIT_COLUMNS:
        result = calculate_runs_test(df, column)
        add_result(result, "runs")

    summary = pd.DataFrame(records)

    summary["adjusted_p_value"] = holm_adjust(summary["p_value"].tolist())

    summary["alpha"] = alpha
    summary["raw_significant"] = summary["p_value"] < alpha
    summary["adjusted_significant"] = summary["adjusted_p_value"] < alpha

    return summary
