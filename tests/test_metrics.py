"""Tests for probabilistic prediction metrics."""

import numpy as np
import pandas as pd
import pytest

from drawiq.metrics import evaluate_predictions


@pytest.fixture
def targets():
    return pd.DataFrame(
        {
            "target_digit_1": [1, 7, 0],
            "target_digit_2": [6, 4, 9],
            "target_digit_3": [3, 2, 0],
        }
    )


@pytest.fixture
def uniform(targets):
    return np.full((len(targets), 3, 10), 0.1)


def test_uniform_log_loss(targets, uniform):
    result = evaluate_predictions(targets, uniform)

    assert result.log_loss == pytest.approx(np.log(10))


def test_uniform_brier_score(targets, uniform):
    result = evaluate_predictions(targets, uniform)

    assert result.brier_score == pytest.approx(0.9)


def test_uniform_accuracy(targets, uniform):
    result = evaluate_predictions(targets, uniform)

    assert result.digit_accuracy == pytest.approx(2 / 9)
    assert result.exact_accuracy == 0


def test_perfect_predictions(targets):
    probabilities = np.eye(10)[targets.to_numpy()]

    result = evaluate_predictions(targets, probabilities)

    assert result.log_loss == pytest.approx(0)
    assert result.brier_score == 0
    assert result.digit_accuracy == 1
    assert result.exact_accuracy == 1


def test_incorrect_predictions(targets):
    probabilities = np.eye(10)[(targets.to_numpy() + 1) % 10]

    result = evaluate_predictions(targets, probabilities)

    assert result.log_loss == pytest.approx(-np.log(np.finfo(float).eps))
    assert result.brier_score == 2
    assert result.digit_accuracy == 0
    assert result.exact_accuracy == 0


def test_observation_count(targets, uniform):
    result = evaluate_predictions(targets, uniform)

    assert result.observations == len(targets)


def test_partial_accuracy(targets):
    actual = targets.to_numpy()
    predicted = actual.copy()

    predicted[0, 0] = (predicted[0, 0] + 1) % 10

    probabilities = np.eye(10)[predicted]

    result = evaluate_predictions(targets, probabilities)

    assert result.digit_accuracy == pytest.approx(8 / 9)
    assert result.exact_accuracy == pytest.approx(2 / 3)


def test_missing_target_column(targets, uniform):
    targets = targets.drop(columns="target_digit_1")

    with pytest.raises(ValueError, match="Missing target"):
        evaluate_predictions(targets, uniform)


def test_empty_targets(targets):
    probabilities = np.empty((0, 3, 10))

    with pytest.raises(ValueError, match="empty"):
        evaluate_predictions(targets.iloc[:0], probabilities)


def test_noninteger_targets(targets, uniform):
    targets = targets.astype(float)

    with pytest.raises(ValueError, match="integers"):
        evaluate_predictions(targets, uniform)


def test_missing_target_values(targets, uniform):
    targets = targets.astype("Int64")
    targets.iloc[0, 0] = pd.NA

    with pytest.raises(ValueError, match="missing"):
        evaluate_predictions(targets, uniform)


@pytest.mark.parametrize("value", [-1, 10])
def test_invalid_target_digits(targets, uniform, value):
    targets.iloc[0, 0] = value

    with pytest.raises(ValueError, match="between 0 and 9"):
        evaluate_predictions(targets, uniform)


@pytest.mark.parametrize(
    "shape",
    [(3, 10), (3, 3, 9), (2, 3, 10)],
)
def test_invalid_probability_shape(targets, shape):
    probabilities = np.full(shape, 0.1)

    with pytest.raises(ValueError, match="shape"):
        evaluate_predictions(targets, probabilities)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_probabilities(targets, uniform, value):
    uniform[0, 0, 0] = value

    with pytest.raises(ValueError, match="finite"):
        evaluate_predictions(targets, uniform)


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_invalid_probability_range(targets, uniform, value):
    uniform[0, 0, 0] = value

    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_predictions(targets, uniform)


def test_invalid_probability_sum(targets, uniform):
    uniform[0, 0, 0] = 0.2

    with pytest.raises(ValueError, match="sum to one"):
        evaluate_predictions(targets, uniform)
