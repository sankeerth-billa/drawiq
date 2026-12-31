"""Preprocessing pipelines for Pick 3 machine learning models."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from drawiq.features import DEFAULT_LAGS, DEFAULT_WINDOWS
from drawiq.validation import DIGIT_COLUMNS


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted preprocessor for the default feature matrix."""

    calendar = [
        "day_of_week",
        "day_of_month",
        "month",
    ]

    flags = [
        "is_weekend",
        "is_evening",
    ] + [f"lag_{lag}_available" for lag in DEFAULT_LAGS]

    lags = [f"{column}_lag_{lag}" for lag in DEFAULT_LAGS for column in DIGIT_COLUMNS]

    numeric = [f"rolling_{window}_observations" for window in DEFAULT_WINDOWS]

    statistics = [f"freq_{digit}" for digit in range(10)] + ["mean", "std"]

    numeric += [
        f"{column}_{statistic}_w{window}"
        for window in DEFAULT_WINDOWS
        for column in DIGIT_COLUMNS
        for statistic in statistics
    ]

    calendar_encoder = OneHotEncoder(
        categories=[
            list(range(7)),
            list(range(1, 32)),
            list(range(1, 13)),
        ],
        sparse_output=False,
    )

    lag_encoder = make_pipeline(
        SimpleImputer(
            strategy="constant",
            fill_value=-1,
            keep_empty_features=True,
        ),
        OneHotEncoder(
            categories=[list(range(-1, 10)) for _ in lags],
            sparse_output=False,
        ),
    )

    numeric_pipeline = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        ),
        StandardScaler(),
    )

    return ColumnTransformer(
        transformers=[
            ("calendar", calendar_encoder, calendar),
            ("lags", lag_encoder, lags),
            ("numeric", numeric_pipeline, numeric),
            ("flags", "passthrough", flags),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
