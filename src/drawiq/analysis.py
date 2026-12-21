"""Exploratory analysis of historical Pick 3 draws."""

from pathlib import Path

import pandas as pd

from drawiq.validation import DIGIT_COLUMNS, validate_draws


def load_processed_draws(file_path: str | Path) -> pd.DataFrame:
    """Load and validate a processed Pick 3 dataset."""
    df = pd.read_csv(
        file_path,
        dtype={"winning_number": str},
        parse_dates=["draw_date"],
    )

    validate_draws(df)

    return df


def overall_digit_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate digit frequencies across all three positions."""
    digits = df[DIGIT_COLUMNS].stack()

    counts = digits.value_counts().reindex(range(10), fill_value=0)
    total = len(digits)

    return pd.DataFrame(
        {
            "count": counts,
            "proportion": counts / total,
            "expected_count": total / 10,
        }
    ).rename_axis("digit")


def positional_digit_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate digit frequencies for each draw position."""
    frequencies = {
        column: df[column].value_counts().reindex(range(10), fill_value=0)
        for column in DIGIT_COLUMNS
    }

    return pd.DataFrame(frequencies).rename_axis("digit")


def winning_number_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate frequencies for all possible Pick 3 outcomes."""
    possible_numbers = [f"{number:03d}" for number in range(1000)]

    counts = df["winning_number"].value_counts().reindex(possible_numbers, fill_value=0)

    return pd.DataFrame(
        {
            "count": counts,
            "proportion": counts / len(df),
            "expected_count": len(df) / 1000,
        }
    ).rename_axis("winning_number")


def session_digit_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate digit proportions for each draw session."""
    frequencies = {}

    for session, draws in df.groupby("draw_session"):
        frequencies[session] = overall_digit_frequency(draws)["proportion"]

    return pd.DataFrame(frequencies).rename_axis("digit")


def yearly_draw_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate historical draw counts by year and session."""
    counts = pd.crosstab(
        df["draw_date"].dt.year,
        df["draw_session"],
    )

    counts = counts.reindex(
        columns=["midday", "evening"],
        fill_value=0,
    )

    counts["total"] = counts.sum(axis=1)

    return counts.rename_axis("year").rename_axis(None, axis=1)


def yearly_digit_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate digit proportions for each calendar year."""
    frequencies = {}

    for year, draws in df.groupby(df["draw_date"].dt.year):
        frequencies[year] = overall_digit_frequency(draws)["proportion"]

    return pd.DataFrame(frequencies).T.rename_axis("year").rename_axis("digit", axis=1)
