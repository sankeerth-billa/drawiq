"""Tests for uniformity and categorical independence."""

import pandas as pd
import pytest

from drawiq import statistical_tests as st


def make_draws(numbers):
    """Build valid synthetic Pick 3 draw records."""
    records = []

    for index, number in enumerate(numbers):
        number = str(number).zfill(3)

        records.append(
            {
                "state": "MD",
                "draw_date": (
                    pd.Timestamp("2010-01-01") + pd.Timedelta(days=index // 2)
                ),
                "draw_session": ("midday" if index % 2 == 0 else "evening"),
                "winning_number": number,
                "digit_1": int(number[0]),
                "digit_2": int(number[1]),
                "digit_3": int(number[2]),
            }
        )

    return pd.DataFrame(records)


@pytest.fixture
def balanced_draws():
    numbers = [number for number in range(1000) for _ in range(6)]

    return make_draws(numbers)


def test_overall_uniformity_balanced(balanced_draws):
    result = st.test_overall_digit_uniformity(balanced_draws)

    assert result.statistic == pytest.approx(0)
    assert result.p_value == pytest.approx(1)
    assert result.degrees_of_freedom == 9
    assert result.sample_size == 18000
    assert result.effect_size == pytest.approx(0)


def test_positional_uniformity_balanced(balanced_draws):
    results = st.test_positional_digit_uniformity(balanced_draws)

    assert len(results) == 3

    for result in results:
        assert result.statistic == pytest.approx(0)
        assert result.p_value == pytest.approx(1)
        assert result.sample_size == 6000
        assert result.degrees_of_freedom == 9


def test_winning_number_uniformity_balanced(balanced_draws):
    result = st.test_winning_number_uniformity(balanced_draws)

    assert result.statistic == pytest.approx(0)
    assert result.p_value == pytest.approx(1)
    assert result.degrees_of_freedom == 999
    assert result.sample_size == 6000


def test_overall_uniformity_biased():
    df = make_draws([0] * 1000)

    result = st.test_overall_digit_uniformity(df)

    assert result.p_value < 0.05
    assert result.statistic > 0
    assert result.effect_size > 0


def test_positional_uniformity_biased():
    df = make_draws([0] * 1000)

    results = st.test_positional_digit_uniformity(df)

    assert all(result.p_value < 0.05 for result in results)


def test_winning_number_uniformity_biased():
    df = make_draws([0] * 6000)

    result = st.test_winning_number_uniformity(df)

    assert result.p_value < 0.05


def test_positional_independence_balanced(balanced_draws):
    results = st.test_positional_independence(balanced_draws)

    assert len(results) == 3

    for result in results:
        assert result.statistic == pytest.approx(0)
        assert result.p_value == pytest.approx(1)
        assert result.effect_size == pytest.approx(0)
        assert result.degrees_of_freedom == 81


def test_positional_independence_dependent():
    numbers = [digit * 111 for digit in range(10) for _ in range(100)]

    df = make_draws(numbers)
    results = st.test_positional_independence(df)

    for result in results:
        assert result.p_value < 0.05
        assert result.effect_size == pytest.approx(1)


def test_session_independence_balanced(balanced_draws):
    results = st.test_session_independence(balanced_draws)

    assert len(results) == 3

    for result in results:
        assert result.statistic == pytest.approx(0)
        assert result.p_value == pytest.approx(1)
        assert result.effect_size == pytest.approx(0)


def test_session_independence_dependent():
    df = make_draws([0, 999] * 500)

    results = st.test_session_independence(df)

    for result in results:
        assert result.p_value < 0.05
        assert result.effect_size == pytest.approx(1)


def test_insufficient_digit_observations():
    df = make_draws([123, 456])

    with pytest.raises(ValueError, match="Expected"):
        st.test_overall_digit_uniformity(df)


def test_insufficient_winning_number_observations():
    df = make_draws(list(range(1000)))

    with pytest.raises(ValueError, match="Expected"):
        st.test_winning_number_uniformity(df)


def test_constant_positions_rejected():
    df = make_draws([111] * 100)

    with pytest.raises(ValueError, match="categories"):
        st.test_positional_independence(df)


def test_invalid_draw_rejected(balanced_draws):
    df = balanced_draws.copy()
    df.loc[0, "digit_1"] = 10

    with pytest.raises(ValueError):
        st.test_overall_digit_uniformity(df)
