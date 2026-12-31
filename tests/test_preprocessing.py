"""Tests for machine learning preprocessing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from drawiq.feature_pipeline import build_feature_matrix
from drawiq.features import DEFAULT_LAGS
from drawiq.preprocessing import build_preprocessor


@pytest.fixture
def features():
    """Generate synthetic chronological draw features."""
    rng = np.random.default_rng(42)

    n = 140
    digits = rng.integers(0, 10, size=(n, 3))
    digits[0] = [0, 9, 0]

    draws = pd.DataFrame(
        {
            "state": ["MD"] * n,
            "draw_date": (
                pd.Timestamp("2020-01-01")
                + pd.to_timedelta(np.arange(n) // 2, unit="D")
            ),
            "draw_session": ["midday" if i % 2 == 0 else "evening" for i in range(n)],
            "winning_number": ["".join(map(str, row)) for row in digits],
            "digit_1": digits[:, 0],
            "digit_2": digits[:, 1],
            "digit_3": digits[:, 2],
        }
    )

    return build_feature_matrix(draws)


def test_preprocessor_type():
    assert isinstance(build_preprocessor(), ColumnTransformer)


def test_preprocessor_is_unfitted():
    preprocessor = build_preprocessor()

    assert not hasattr(preprocessor, "transformers_")


def test_transformed_dimensions(features):
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)

    assert features.shape == (140, 181)
    assert transformed.shape == (140, 438)


def test_transformed_feature_groups(features):
    preprocessor = build_preprocessor()
    preprocessor.fit(features)

    expected = {
        "calendar": 50,
        "lags": 231,
        "numeric": 148,
        "flags": 9,
    }

    for group, count in expected.items():
        indices = preprocessor.output_indices_[group]

        assert indices.stop - indices.start == count


def test_missing_values_handled(features):
    assert features.isna().any().any()

    transformed = build_preprocessor().fit_transform(features)

    assert np.isfinite(transformed).all()


def test_unique_feature_names(features):
    preprocessor = build_preprocessor()
    preprocessor.fit(features)

    names = preprocessor.get_feature_names_out()

    assert len(names) == 438
    assert len(set(names)) == 438


def test_missing_lag_category(features):
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)

    start = preprocessor.output_indices_["lags"].start

    first_lag = transformed[0, start : start + 11]

    expected = np.zeros(11)
    expected[0] = 1

    np.testing.assert_array_equal(first_lag, expected)


def test_observed_zero_differs_from_missing(features):
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)

    start = preprocessor.output_indices_["lags"].start

    observed_zero = transformed[1, start : start + 11]

    expected = np.zeros(11)
    expected[1] = 1

    np.testing.assert_array_equal(
        observed_zero,
        expected,
    )


def test_binary_features_preserved(features):
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)

    columns = [
        "is_weekend",
        "is_evening",
    ] + [f"lag_{lag}_available" for lag in DEFAULT_LAGS]

    actual = transformed[
        :,
        preprocessor.output_indices_["flags"],
    ]

    np.testing.assert_array_equal(
        actual,
        features[columns].to_numpy(),
    )


def test_numeric_standardization(features):
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)

    numeric = transformed[
        :,
        preprocessor.output_indices_["numeric"],
    ]

    np.testing.assert_allclose(
        numeric.mean(axis=0),
        0,
        atol=1e-10,
    )


def test_validation_transformation(features):
    train = features.iloc[:100]
    validation = features.iloc[100:]

    preprocessor = build_preprocessor()

    train_values = preprocessor.fit_transform(train)
    validation_values = preprocessor.transform(validation)

    assert train_values.shape == (100, 438)
    assert validation_values.shape == (40, 438)

    assert np.isfinite(validation_values).all()


def test_validation_does_not_change_training_statistics(
    features,
):
    train = features.iloc[:100]
    validation = features.iloc[100:].copy()

    preprocessor = build_preprocessor()
    preprocessor.fit(train)

    numeric = preprocessor.named_transformers_["numeric"]

    imputer = numeric.named_steps["simpleimputer"]
    scaler = numeric.named_steps["standardscaler"]

    medians = imputer.statistics_.copy()
    means = scaler.mean_.copy()
    scales = scaler.scale_.copy()

    validation["rolling_10_observations"] = 0

    preprocessor.transform(validation)

    np.testing.assert_array_equal(
        imputer.statistics_,
        medians,
    )

    np.testing.assert_array_equal(
        scaler.mean_,
        means,
    )

    np.testing.assert_array_equal(
        scaler.scale_,
        scales,
    )


def test_valid_unseen_calendar_category(features):
    train = features.iloc[:20]
    validation = features.iloc[20:25].copy()

    validation["month"] = 12

    preprocessor = build_preprocessor()
    preprocessor.fit(train)

    transformed = preprocessor.transform(validation)

    assert transformed.shape == (5, 438)
    assert np.isfinite(transformed).all()


def test_input_not_modified(features):
    original = features.copy(deep=True)

    build_preprocessor().fit_transform(features)

    pd.testing.assert_frame_equal(features, original)


def test_transformation_reproducibility(features):
    first = build_preprocessor().fit_transform(features)
    second = build_preprocessor().fit_transform(features)

    np.testing.assert_allclose(first, second)
