"""Tests for exploratory Pick 3 analysis."""

import pandas as pd
import pytest

from drawiq.analysis import (
    load_processed_draws,
    overall_digit_frequency,
    positional_digit_frequency,
    session_digit_frequency,
    winning_number_frequency,
    yearly_digit_frequency,
    yearly_draw_counts,
)


@pytest.fixture
def sample_draws():
    """Create a small dataset with known digit frequencies."""
    return pd.DataFrame(
        {
            "state": ["MD", "MD", "MD"],
            "draw_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"]),
            "draw_session": ["midday", "evening", "midday"],
            "winning_number": ["007", "123", "007"],
            "digit_1": [0, 1, 0],
            "digit_2": [0, 2, 0],
            "digit_3": [7, 3, 7],
        }
    )


def test_load_processed_draws(sample_draws, tmp_path):
    file_path = tmp_path / "draws.csv"
    sample_draws.to_csv(file_path, index=False)

    result = load_processed_draws(file_path)

    assert len(result) == 3
    assert result["winning_number"].tolist() == ["007", "123", "007"]


def test_load_invalid_dataset(sample_draws, tmp_path):
    file_path = tmp_path / "invalid.csv"
    sample_draws.loc[0, "digit_1"] = 9
    sample_draws.to_csv(file_path, index=False)

    with pytest.raises(ValueError):
        load_processed_draws(file_path)


def test_overall_digit_counts(sample_draws):
    result = overall_digit_frequency(sample_draws)

    assert result.loc[0, "count"] == 4
    assert result.loc[7, "count"] == 2
    assert result["count"].sum() == 9


def test_overall_digit_coverage(sample_draws):
    result = overall_digit_frequency(sample_draws)

    assert result.index.tolist() == list(range(10))
    assert result.loc[9, "count"] == 0


def test_overall_digit_proportions(sample_draws):
    result = overall_digit_frequency(sample_draws)

    assert result["proportion"].sum() == pytest.approx(1.0)
    assert result.loc[0, "proportion"] == pytest.approx(4 / 9)


def test_overall_expected_counts(sample_draws):
    result = overall_digit_frequency(sample_draws)

    assert result["expected_count"].sum() == pytest.approx(9)
    assert result.loc[0, "expected_count"] == pytest.approx(0.9)


def test_positional_digit_counts(sample_draws):
    result = positional_digit_frequency(sample_draws)

    assert result.loc[0, "digit_1"] == 2
    assert result.loc[2, "digit_2"] == 1
    assert result.loc[7, "digit_3"] == 2


def test_positional_frequency_totals(sample_draws):
    result = positional_digit_frequency(sample_draws)

    assert result.shape == (10, 3)
    assert (result.sum() == 3).all()


def test_winning_number_counts(sample_draws):
    result = winning_number_frequency(sample_draws)

    assert result.loc["007", "count"] == 2
    assert result.loc["123", "count"] == 1
    assert result["count"].sum() == 3


def test_winning_number_coverage(sample_draws):
    result = winning_number_frequency(sample_draws)

    assert len(result) == 1000
    assert result.index[0] == "000"
    assert result.index[-1] == "999"
    assert result.loc["999", "count"] == 0


def test_winning_number_proportions(sample_draws):
    result = winning_number_frequency(sample_draws)

    assert result["proportion"].sum() == pytest.approx(1.0)
    assert result.loc["007", "proportion"] == pytest.approx(2 / 3)


def test_winning_number_expected_counts(sample_draws):
    result = winning_number_frequency(sample_draws)

    assert result["expected_count"].sum() == pytest.approx(3)
    assert result.loc["007", "expected_count"] == pytest.approx(0.003)


def test_session_frequency_columns(sample_draws):
    result = session_digit_frequency(sample_draws)

    assert set(result.columns) == {"midday", "evening"}
    assert result.shape == (10, 2)


def test_session_frequency_proportions(sample_draws):
    result = session_digit_frequency(sample_draws)

    assert result.loc[0, "midday"] == pytest.approx(2 / 3)
    assert result.loc[1, "evening"] == pytest.approx(1 / 3)
    assert result.loc[0, "evening"] == 0


def test_session_frequency_totals(sample_draws):
    result = session_digit_frequency(sample_draws)

    for total in result.sum():
        assert total == pytest.approx(1.0)


def test_yearly_draw_counts(sample_draws):
    result = yearly_draw_counts(sample_draws)

    assert result.loc[2026, "midday"] == 2
    assert result.loc[2026, "evening"] == 1
    assert result.loc[2026, "total"] == 3


def test_yearly_draw_counts_multiple_years(sample_draws):
    sample_draws.loc[2, "draw_date"] = pd.Timestamp("2027-01-02")

    result = yearly_draw_counts(sample_draws)

    assert result.loc[2026, "total"] == 2
    assert result.loc[2027, "total"] == 1
    assert result.loc[2027, "evening"] == 0
    assert result["total"].sum() == 3


def test_yearly_draw_counts_missing_session(sample_draws):
    midday = sample_draws[sample_draws["draw_session"] == "midday"]

    result = yearly_draw_counts(midday)

    assert result.loc[2026, "midday"] == 2
    assert result.loc[2026, "evening"] == 0


def test_yearly_digit_frequency(sample_draws):
    result = yearly_digit_frequency(sample_draws)

    assert result.shape == (1, 10)
    assert result.loc[2026, 0] == pytest.approx(4 / 9)
    assert result.loc[2026, 7] == pytest.approx(2 / 9)


def test_yearly_digit_frequency_multiple_years(sample_draws):
    sample_draws.loc[2, "draw_date"] = pd.Timestamp("2027-01-02")

    result = yearly_digit_frequency(sample_draws)

    assert result.index.tolist() == [2026, 2027]
    assert result.loc[2027, 0] == pytest.approx(2 / 3)
    assert result.loc[2027, 7] == pytest.approx(1 / 3)

    for total in result.sum(axis=1):
        assert total == pytest.approx(1.0)
