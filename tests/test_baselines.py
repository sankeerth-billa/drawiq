"""Tests for probability baseline models."""

import numpy as np
import pandas as pd
import pytest

from drawiq.baselines import (
    historical_frequency_probabilities,
    uniform_probabilities,
)
from drawiq.metrics import DIGIT_TARGETS


@pytest.fixture
def targets():
    """Create synthetic training targets."""
    return pd.DataFrame(
        {
            "target_digit_1": [0, 0, 1, 2],
            "target_digit_2": [3, 3, 3, 4],
            "target_digit_3": [7, 8, 9, 9],
        }
    )


def test_uniform_shape():
    probabilities = uniform_probabilities(50)
    assert probabilities.shape == (50, 3, 10)


def test_uniform_values():
    probabilities = uniform_probabilities(10)
    np.testing.assert_allclose(probabilities, 0.1)


def test_uniform_normalization():
    probabilities = uniform_probabilities(20)
    np.testing.assert_allclose(
        probabilities.sum(axis=2),
        1.0,
    )


def test_uniform_single_observation():
    probabilities = uniform_probabilities(1)
    assert probabilities.shape == (1, 3, 10)


@pytest.mark.parametrize(
    "n",
    [0, -1, 1.5, True, False, "10"],
)
def test_invalid_uniform_observations(n):
    with pytest.raises(ValueError):
        uniform_probabilities(n)


def test_historical_shape(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        25,
    )
    assert probabilities.shape == (25, 3, 10)


def test_historical_normalization(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        20,
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=2),
        1.0,
    )


def test_historical_probability_bounds(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        10,
    )

    assert np.isfinite(probabilities).all()
    assert (probabilities > 0).all()
    assert (probabilities < 1).all()


def test_laplace_smoothing(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        1,
        alpha=1.0,
    )

    expected = (
        np.array(
            [3, 2, 2, 1, 1, 1, 1, 1, 1, 1],
            dtype=float,
        )
        / 14
    )

    np.testing.assert_allclose(
        probabilities[0, 0],
        expected,
    )


def test_custom_smoothing(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        1,
        alpha=0.5,
    )

    assert np.isclose(
        probabilities[0, 0, 0],
        2.5 / 9,
    )

    assert np.isclose(
        probabilities[0, 0, 9],
        0.5 / 9,
    )


def test_unobserved_digits_receive_probability(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        1,
    )

    assert np.isclose(
        probabilities[0, 0, 9],
        1 / 14,
    )


def test_position_specific_distributions(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        1,
    )

    predicted = probabilities[0].argmax(axis=1)

    np.testing.assert_array_equal(
        predicted,
        [0, 3, 9],
    )


def test_fixed_predictions(targets):
    probabilities = historical_frequency_probabilities(
        targets,
        100,
    )

    assert np.allclose(
        probabilities,
        probabilities[0],
    )


def test_balanced_history_matches_uniform():
    targets = pd.DataFrame({column: np.arange(10) for column in DIGIT_TARGETS})

    historical = historical_frequency_probabilities(
        targets,
        20,
    )

    uniform = uniform_probabilities(20)

    np.testing.assert_allclose(
        historical,
        uniform,
    )


def test_historical_input_unchanged(targets):
    original = targets.copy(deep=True)

    historical_frequency_probabilities(
        targets,
        10,
    )

    pd.testing.assert_frame_equal(
        targets,
        original,
    )


def test_historical_order_invariance(targets):
    original = historical_frequency_probabilities(
        targets,
        5,
    )

    shuffled = historical_frequency_probabilities(
        targets.sample(frac=1, random_state=42),
        5,
    )

    np.testing.assert_allclose(
        original,
        shuffled,
    )


def test_prediction_count_does_not_change_distribution(
    targets,
):
    short = historical_frequency_probabilities(
        targets,
        1,
    )

    long = historical_frequency_probabilities(
        targets,
        100,
    )

    np.testing.assert_allclose(short[0], long[0])


def test_missing_target_column(targets):
    invalid = targets.drop(columns=["target_digit_1"])

    with pytest.raises(ValueError):
        historical_frequency_probabilities(
            invalid,
            10,
        )


def test_empty_training_targets(targets):
    with pytest.raises(ValueError):
        historical_frequency_probabilities(
            targets.iloc[:0],
            10,
        )


def test_missing_training_digit(targets):
    targets["target_digit_1"] = targets["target_digit_1"].astype("Int64")

    targets.loc[0, "target_digit_1"] = pd.NA

    with pytest.raises(ValueError):
        historical_frequency_probabilities(
            targets,
            10,
        )


def test_non_integer_training_digit(targets):
    targets["target_digit_1"] = targets["target_digit_1"].astype(float)

    targets.loc[0, "target_digit_1"] = 1.5

    with pytest.raises(ValueError):
        historical_frequency_probabilities(
            targets,
            10,
        )


@pytest.mark.parametrize("digit", [-1, 10])
def test_out_of_range_training_digit(targets, digit):
    targets.loc[0, "target_digit_1"] = digit

    with pytest.raises(ValueError):
        historical_frequency_probabilities(
            targets,
            10,
        )


@pytest.mark.parametrize(
    "alpha",
    [0, -1, np.nan, np.inf, -np.inf, True, "1"],
)
def test_invalid_smoothing(targets, alpha):
    with pytest.raises(ValueError):
        historical_frequency_probabilities(
            targets,
            10,
            alpha=alpha,
        )


@pytest.mark.parametrize(
    "n",
    [0, -1, 1.5, True, False, "10"],
)
def test_invalid_historical_observations(targets, n):
    with pytest.raises(ValueError):
        historical_frequency_probabilities(
            targets,
            n,
        )
