"""Tests for temporal analysis of Pick 3 draws."""

import pandas as pd
import pytest

from drawiq.temporal import (
    build_draw_slots,
    build_lagged_pairs,
    calculate_autocorrelation,
    calculate_runs_test,
)


def make_draws(values):
    """Build synthetic draws with identical digit positions."""
    records = []

    for index, value in enumerate(values):
        records.append(
            {
                "state": "MD",
                "draw_date": (
                    pd.Timestamp("2010-01-01") + pd.Timedelta(days=index // 2)
                ),
                "draw_session": ("midday" if index % 2 == 0 else "evening"),
                "winning_number": str(value) * 3,
                "digit_1": value,
                "digit_2": value,
                "digit_3": value,
            }
        )

    return pd.DataFrame(records)


def test_draw_slots_contiguous():
    df = make_draws([1, 2, 3, 4, 5, 6])

    result = build_draw_slots(df)

    assert result["draw_slot"].tolist() == list(range(6))


def test_draw_slots_sorted():
    df = make_draws([1, 2, 3, 4])
    df = df.iloc[::-1]

    result = build_draw_slots(df)

    assert result["draw_slot"].tolist() == [0, 1, 2, 3]
    assert result["digit_1"].tolist() == [1, 2, 3, 4]


def test_draw_slots_preserve_gaps():
    df = make_draws([1, 2, 3, 4, 5, 6])
    df = df.drop(index=2)

    result = build_draw_slots(df)

    assert result["draw_slot"].tolist() == [0, 1, 3, 4, 5]


def test_draw_slots_do_not_modify_input():
    df = make_draws([1, 2, 3, 4])
    original = df.copy()

    build_draw_slots(df)

    pd.testing.assert_frame_equal(df, original)


def test_multiple_states_rejected():
    df = make_draws([1, 2, 3, 4])
    df.loc[0, "state"] = "VA"

    with pytest.raises(ValueError, match="one state"):
        build_draw_slots(df)


def test_lag_one_pairs():
    df = make_draws([1, 2, 3, 4])

    result = build_lagged_pairs(df, "digit_1", 1)

    assert result["draw_slot"].tolist() == [1, 2, 3]
    assert result["current_value"].tolist() == [2, 3, 4]
    assert result["lagged_value"].tolist() == [1, 2, 3]


def test_lag_two_pairs():
    df = make_draws([1, 2, 3, 4])

    result = build_lagged_pairs(df, "digit_1", 2)

    assert result["draw_slot"].tolist() == [2, 3]
    assert result["current_value"].tolist() == [3, 4]
    assert result["lagged_value"].tolist() == [1, 2]


def test_lag_pairs_do_not_bridge_missing_slots():
    df = make_draws([1, 2, 3, 4, 5, 6])
    df = df.drop(index=2)

    result = build_lagged_pairs(df, "digit_1", 1)

    assert result["draw_slot"].tolist() == [1, 4, 5]
    assert result["current_value"].tolist() == [2, 5, 6]
    assert result["lagged_value"].tolist() == [1, 4, 5]


def test_exact_lag_across_intermediate_gap():
    df = make_draws([1, 2, 3, 4])
    df = df.drop(index=2)

    result = build_lagged_pairs(df, "digit_1", 2)

    assert result["draw_slot"].tolist() == [3]
    assert result["current_value"].tolist() == [4]
    assert result["lagged_value"].tolist() == [2]


def test_empty_lag_pairs():
    df = make_draws([1, 2, 3, 4])

    result = build_lagged_pairs(df, "digit_1", 10)

    assert result.empty
    assert result.columns.tolist() == [
        "draw_slot",
        "current_value",
        "lagged_value",
    ]


@pytest.mark.parametrize("lag", [0, -1, 1.5, True])
def test_invalid_lag(lag):
    df = make_draws([1, 2, 3, 4])

    with pytest.raises(ValueError, match="positive integer"):
        build_lagged_pairs(df, "digit_1", lag)


def test_invalid_lag_column():
    df = make_draws([1, 2, 3, 4])

    with pytest.raises(ValueError, match="Invalid digit column"):
        build_lagged_pairs(df, "digit_4", 1)


def test_positive_autocorrelation():
    df = make_draws(list(range(10)))

    result = calculate_autocorrelation(df, "digit_1", 1, permutations=199)

    assert result.correlation == pytest.approx(1)
    assert result.sample_size == 9


def test_negative_autocorrelation():
    df = make_draws([0, 9] * 50)

    result = calculate_autocorrelation(df, "digit_1", 1, permutations=199)

    assert result.correlation == pytest.approx(-1)
    assert result.p_value < 0.05


def test_autocorrelation_reproducibility():
    df = make_draws(list(range(10)) * 10)

    first = calculate_autocorrelation(df, "digit_1", 1, permutations=99, seed=42)

    second = calculate_autocorrelation(df, "digit_1", 1, permutations=99, seed=42)

    assert first == second


def test_autocorrelation_probability_bounds():
    df = make_draws(list(range(10)) * 10)

    result = calculate_autocorrelation(df, "digit_1", 1, permutations=99)

    assert 0.01 <= result.p_value <= 1
    assert -1 <= result.correlation <= 1
    assert result.permutations == 99


def test_autocorrelation_constant_values():
    df = make_draws([5] * 20)

    with pytest.raises(ValueError, match="nonconstant"):
        calculate_autocorrelation(df, "digit_1", 1)


def test_autocorrelation_insufficient_pairs():
    df = make_draws([1, 2, 3])

    with pytest.raises(ValueError, match="Insufficient"):
        calculate_autocorrelation(df, "digit_1", 1)


@pytest.mark.parametrize("permutations", [0, -1, 1.5, True])
def test_invalid_permutations(permutations):
    df = make_draws(list(range(10)))

    with pytest.raises(ValueError, match="positive integer"):
        calculate_autocorrelation(df, "digit_1", 1, permutations=permutations)


def test_degenerate_permutations():
    df = make_draws([0, 0, 1, 0, 0])

    result = calculate_autocorrelation(df, "digit_1", 1, permutations=99)

    assert 0 < result.p_value <= 1


def test_autocorrelation_gap_sample_size():
    df = make_draws([1, 2, 3, 4, 5, 6])
    df = df.drop(index=2)

    result = calculate_autocorrelation(df, "digit_1", 1, permutations=99)

    assert result.sample_size == 3


def test_runs_alternating_sequence():
    df = make_draws([0, 9] * 50)

    result = calculate_runs_test(df, "digit_1")

    assert result.observed_runs == 100
    assert result.expected_runs == pytest.approx(51)
    assert result.z_statistic > 0
    assert result.p_value < 0.05


def test_runs_clustered_sequence():
    df = make_draws([0] * 50 + [9] * 50)

    result = calculate_runs_test(df, "digit_1")

    assert result.observed_runs == 2
    assert result.expected_runs == pytest.approx(51)
    assert result.z_statistic < 0
    assert result.p_value < 0.05


def test_runs_preserve_segments():
    df = make_draws([0, 0, 9, 9, 5, 0, 0, 9, 9])
    df = df.drop(index=4)

    result = calculate_runs_test(df, "digit_1")

    assert result.segments == 2
    assert result.sample_size == 8
    assert result.observed_runs == 4
    assert result.expected_runs == pytest.approx(6)


def test_runs_constant_values():
    df = make_draws([0] * 20)

    with pytest.raises(ValueError, match="Insufficient variation"):
        calculate_runs_test(df, "digit_1")


def test_runs_invalid_column():
    df = make_draws([0, 9] * 10)

    with pytest.raises(ValueError, match="Invalid digit column"):
        calculate_runs_test(df, "digit_4")
