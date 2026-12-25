"""Tests for historical feature construction."""

import numpy as np
import pandas as pd
import pytest

from drawiq.features import (
    build_calendar_features,
    build_lag_features,
    build_rolling_frequency_features,
    build_rolling_statistical_features,
)


@pytest.fixture
def draws():
    """Return a small dataset with one missing draw slot."""
    return pd.DataFrame(
        {
            "state": ["MD"] * 4,
            "draw_date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                ]
            ),
            "draw_session": ["midday", "evening", "evening", "midday"],
            "winning_number": ["163", "761", "888", "227"],
            "digit_1": [1, 7, 8, 2],
            "digit_2": [6, 6, 8, 2],
            "digit_3": [3, 1, 8, 7],
        }
    )


def test_calendar_features(draws):
    result = build_calendar_features(draws)

    assert result.shape == (4, 6)
    assert result["draw_slot"].tolist() == [0, 1, 3, 4]
    assert result["is_evening"].tolist() == [0, 1, 1, 0]
    assert result["day_of_week"].tolist() == [0, 0, 1, 2]


def test_lag_alignment(draws):
    result = build_lag_features(draws, lags=(1, 2))
    result = result.set_index("draw_slot")

    assert result.loc[1, "digit_1_lag_1"] == 1
    assert result.loc[3, "digit_1_lag_2"] == 7
    assert result.loc[4, "digit_1_lag_1"] == 8


def test_lag_missing_slot(draws):
    result = build_lag_features(draws, lags=(1,))
    result = result.set_index("draw_slot")

    assert result.loc[3, "lag_1_available"] == 0
    assert pd.isna(result.loc[3, "digit_1_lag_1"])


def test_initial_lag_unavailable(draws):
    result = build_lag_features(draws, lags=(1,))

    assert result.loc[0, "lag_1_available"] == 0
    assert pd.isna(result.loc[0, "digit_1_lag_1"])


@pytest.mark.parametrize(
    "lags",
    [(), (0,), (-1,), (1, 1), (True,), (1.5,)],
)
def test_invalid_lags(draws, lags):
    with pytest.raises(ValueError):
        build_lag_features(draws, lags=lags)


def test_rolling_frequency_with_gap(draws):
    result = build_rolling_frequency_features(draws, windows=(3,)).set_index(
        "draw_slot"
    )

    assert result.loc[3, "rolling_3_observations"] == 2

    assert result.loc[3, "digit_1_freq_1_w3"] == 0.5
    assert result.loc[3, "digit_1_freq_7_w3"] == 0.5
    assert result.loc[3, "digit_1_freq_0_w3"] == 0.0


def test_rolling_frequency_normalization(draws):
    result = build_rolling_frequency_features(draws, windows=(3,))

    columns = [f"digit_1_freq_{digit}_w3" for digit in range(10)]

    np.testing.assert_allclose(
        result.loc[1:, columns].sum(axis=1),
        1.0,
    )


def test_rolling_frequency_no_history(draws):
    result = build_rolling_frequency_features(draws, windows=(3,))

    assert result.loc[0, "rolling_3_observations"] == 0
    assert pd.isna(result.loc[0, "digit_1_freq_0_w3"])


def test_rolling_statistics_with_gap(draws):
    result = build_rolling_statistical_features(draws, windows=(3,)).set_index(
        "draw_slot"
    )

    assert result.loc[3, "digit_1_mean_w3"] == 4.0

    np.testing.assert_allclose(
        result.loc[3, "digit_1_std_w3"],
        3.0,
    )


def test_rolling_statistics_no_history(draws):
    result = build_rolling_statistical_features(draws, windows=(3,))

    assert pd.isna(result.loc[0, "digit_1_mean_w3"])
    assert pd.isna(result.loc[0, "digit_1_std_w3"])


@pytest.mark.parametrize(
    "windows",
    [(), (0,), (-1,), (2, 2), (True,), (2.5,)],
)
def test_invalid_windows(draws, windows):
    with pytest.raises(ValueError):
        build_rolling_frequency_features(draws, windows=windows)

    with pytest.raises(ValueError):
        build_rolling_statistical_features(draws, windows=windows)
