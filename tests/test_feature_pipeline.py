"""Tests for supervised datasets and leakage prevention."""

import pandas as pd
import pytest

from drawiq.feature_pipeline import (
    build_feature_matrix,
    build_supervised_dataset,
)
from drawiq.targets import build_targets


@pytest.fixture
def draws():
    """Return chronological synthetic draw observations."""
    return pd.DataFrame(
        {
            "state": ["MD"] * 4,
            "draw_date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                ]
            ),
            "draw_session": ["midday", "evening", "midday", "evening"],
            "winning_number": ["163", "761", "090", "888"],
            "digit_1": [1, 7, 0, 8],
            "digit_2": [6, 6, 9, 8],
            "digit_3": [3, 1, 0, 8],
        }
    )


def test_default_feature_dimensions(draws):
    X = build_feature_matrix(draws)

    assert X.shape == (4, 181)


def test_custom_feature_dimensions(draws):
    X = build_feature_matrix(
        draws,
        lags=(1,),
        windows=(2,),
    )

    assert X.shape == (4, 46)


def test_target_dimensions(draws):
    targets = build_targets(draws)

    assert targets.shape == (4, 5)


def test_target_leading_zero(draws):
    targets = build_targets(draws)

    assert targets.loc[2, "target_outcome"] == "090"


def test_target_alignment(draws):
    X, y = build_supervised_dataset(draws)

    assert X.index.equals(y.index)
    assert X.index.is_unique
    assert X.index.is_monotonic_increasing


def test_feature_target_separation(draws):
    X, y = build_supervised_dataset(draws)

    assert "draw_slot" not in X.columns
    assert not any(c.startswith("target_") for c in X)
    assert not set(X.columns) & set(y.columns)


def test_feature_names_unique(draws):
    X = build_feature_matrix(draws)

    assert X.columns.is_unique


def test_no_missing_targets(draws):
    _, y = build_supervised_dataset(draws)

    assert y.notna().all().all()


def test_current_and_future_outcome_leakage(draws):
    X, y = build_supervised_dataset(draws)

    modified = draws.copy()
    modified.loc[2:, "winning_number"] = "999"
    modified.loc[2:, ["digit_1", "digit_2", "digit_3"]] = 9

    X_modified, y_modified = build_supervised_dataset(modified)

    pd.testing.assert_frame_equal(
        X.iloc[:3],
        X_modified.iloc[:3],
    )

    pd.testing.assert_frame_equal(
        y.iloc[:2],
        y_modified.iloc[:2],
    )

    assert not y.iloc[2:].equals(y_modified.iloc[2:])


def test_historical_prefix_invariance(draws):
    X, y = build_supervised_dataset(draws)

    X_prefix, y_prefix = build_supervised_dataset(draws.iloc[:3].copy())

    pd.testing.assert_frame_equal(X.iloc[:3], X_prefix)
    pd.testing.assert_frame_equal(y.iloc[:3], y_prefix)


def test_unsorted_input(draws):
    X, y = build_supervised_dataset(draws)

    shuffled = draws.iloc[[3, 0, 2, 1]].copy()

    X_shuffled, y_shuffled = build_supervised_dataset(shuffled)

    pd.testing.assert_frame_equal(X, X_shuffled)
    pd.testing.assert_frame_equal(y, y_shuffled)
