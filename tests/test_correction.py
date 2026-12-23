"""Tests for multiple-testing correction."""

import numpy as np
import pytest

from drawiq.correction import holm_adjust


def test_known_holm_adjustment():
    raw = [0.04, 0.01, 0.03, 0.002, 0.50]
    expected = [0.09, 0.04, 0.09, 0.01, 0.50]

    np.testing.assert_allclose(holm_adjust(raw), expected)


def test_empty_input():
    assert holm_adjust([]).size == 0


def test_single_p_value():
    np.testing.assert_allclose(holm_adjust([0.03]), [0.03])


def test_zero_p_values():
    np.testing.assert_allclose(
        holm_adjust([0.0, 0.0, 0.0]),
        [0.0, 0.0, 0.0],
    )


def test_one_p_values():
    np.testing.assert_allclose(
        holm_adjust([1.0, 1.0, 1.0]),
        [1.0, 1.0, 1.0],
    )


def test_equal_p_values():
    np.testing.assert_allclose(
        holm_adjust([0.01, 0.01, 0.01]),
        [0.03, 0.03, 0.03],
    )


def test_adjusted_values_not_smaller_than_raw():
    raw = np.array([0.001, 0.02, 0.15, 0.7])

    assert (holm_adjust(raw) >= raw).all()


def test_adjusted_values_are_bounded():
    adjusted = holm_adjust([0.5, 0.7, 0.9])

    assert ((adjusted >= 0) & (adjusted <= 1)).all()


def test_monotonic_adjustment():
    raw = np.array([0.001, 0.01, 0.02, 0.04, 0.5])
    adjusted = holm_adjust(raw)

    assert (np.diff(adjusted) >= 0).all()


def test_input_not_modified():
    raw = np.array([0.04, 0.01, 0.03])
    original = raw.copy()

    holm_adjust(raw)

    np.testing.assert_array_equal(raw, original)


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_invalid_probability(value):
    with pytest.raises(ValueError, match="between zero and one"):
        holm_adjust([value])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_probability(value):
    with pytest.raises(ValueError, match="finite"):
        holm_adjust([value])


def test_multidimensional_input():
    with pytest.raises(ValueError, match="one-dimensional"):
        holm_adjust([[0.01, 0.02], [0.03, 0.04]])
