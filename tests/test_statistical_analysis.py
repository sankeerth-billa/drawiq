"""Integration tests for the statistical research pipeline."""

import numpy as np
import pandas as pd
import pytest

from drawiq.correction import holm_adjust
from drawiq.statistical_analysis import (
    DEFAULT_ALPHA,
    DEFAULT_LAGS,
    run_statistical_analysis,
)


@pytest.fixture(scope="module")
def synthetic_draws():
    """Generate reproducible draws with balanced outcome counts."""
    rng = np.random.default_rng(42)

    numbers = np.tile(np.arange(1000), 6)
    rng.shuffle(numbers)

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


@pytest.fixture(scope="module")
def results(synthetic_draws):
    """Execute the complete statistical pipeline once."""
    return run_statistical_analysis(
        synthetic_draws,
        permutations=49,
        seed=42,
    )


def test_total_statistical_tests(results):
    assert len(results) == 29


def test_unique_test_names(results):
    assert results["name"].is_unique


def test_expected_categories(results):
    expected = {
        "uniformity": 5,
        "positional_independence": 3,
        "session_independence": 3,
        "autocorrelation": 15,
        "runs": 3,
    }

    assert results["category"].value_counts().to_dict() == expected


def test_required_result_columns(results):
    expected = {
        "name",
        "category",
        "sample_size",
        "p_value",
        "adjusted_p_value",
        "alpha",
        "raw_significant",
        "adjusted_significant",
    }

    assert expected.issubset(results.columns)


def test_raw_probability_bounds(results):
    assert results["p_value"].between(0, 1).all()


def test_adjusted_probability_bounds(results):
    assert results["adjusted_p_value"].between(0, 1).all()


def test_adjusted_probabilities_not_smaller(results):
    assert (results["adjusted_p_value"] >= results["p_value"]).all()


def test_holm_correction_applied(results):
    expected = holm_adjust(results["p_value"].tolist())

    np.testing.assert_allclose(
        results["adjusted_p_value"].to_numpy(),
        expected,
    )


def test_default_alpha(results):
    assert results["alpha"].eq(DEFAULT_ALPHA).all()


def test_raw_significance_decisions(results):
    expected = results["p_value"] < DEFAULT_ALPHA

    pd.testing.assert_series_equal(
        results["raw_significant"],
        expected,
        check_names=False,
    )


def test_adjusted_significance_decisions(results):
    expected = results["adjusted_p_value"] < DEFAULT_ALPHA

    pd.testing.assert_series_equal(
        results["adjusted_significant"],
        expected,
        check_names=False,
    )


def test_correction_cannot_create_significance(results):
    assert not (results["adjusted_significant"] & ~results["raw_significant"]).any()


def test_expected_autocorrelation_lags(results):
    temporal = results[results["category"] == "autocorrelation"]

    assert set(temporal["lag"]) == set(DEFAULT_LAGS)
    assert len(temporal) == 15


def test_autocorrelation_sample_sizes(results):
    temporal = results[results["category"] == "autocorrelation"]

    expected = 6000 - temporal["lag"]

    np.testing.assert_array_equal(
        temporal["sample_size"].to_numpy(),
        expected.to_numpy(),
    )


def test_permutation_configuration(results):
    temporal = results[results["category"] == "autocorrelation"]

    assert temporal["permutations"].eq(49).all()


def test_balanced_uniformity_results(results):
    uniformity = results[results["category"] == "uniformity"]

    np.testing.assert_allclose(
        uniformity["p_value"].to_numpy(),
        np.ones(5),
    )


def test_sample_sizes_positive(results):
    assert results["sample_size"].gt(0).all()


def test_pipeline_reproducibility(synthetic_draws, results):
    repeated = run_statistical_analysis(
        synthetic_draws,
        permutations=49,
        seed=42,
    )

    pd.testing.assert_frame_equal(results, repeated)


def test_pipeline_does_not_modify_input(synthetic_draws):
    original = synthetic_draws.copy(deep=True)

    run_statistical_analysis(
        synthetic_draws,
        permutations=9,
    )

    pd.testing.assert_frame_equal(synthetic_draws, original)


@pytest.mark.parametrize(
    "alpha",
    [0, 1, -0.05, 1.05, np.nan],
)
def test_invalid_alpha(synthetic_draws, alpha):
    with pytest.raises(ValueError, match="Alpha"):
        run_statistical_analysis(
            synthetic_draws,
            alpha=alpha,
            permutations=9,
        )


def test_invalid_dataset_rejected(synthetic_draws):
    invalid = synthetic_draws.copy()
    invalid.loc[0, "digit_1"] = 10

    with pytest.raises(ValueError):
        run_statistical_analysis(
            invalid,
            permutations=9,
        )
