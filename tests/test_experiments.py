"""Tests for reproducible model comparison experiments."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from drawiq.baselines import historical_frequency_probabilities
from drawiq.experiments import (
    compare_models,
    run_validation_experiment,
    selected_model_builders,
)
from drawiq.feature_pipeline import build_supervised_dataset
from drawiq.metrics import evaluate_predictions
from drawiq.models import (
    build_logistic_model,
    build_random_forest_model,
    build_xgboost_model,
)
from drawiq.splitting import (
    DatasetPartition,
    chronological_split,
)


@pytest.fixture(scope="module")
def draws():
    rng = np.random.default_rng(42)

    n = 100

    digits = np.column_stack(
        [np.concatenate([rng.permutation(10) for _ in range(10)]) for _ in range(3)]
    )

    return pd.DataFrame(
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


@pytest.fixture(scope="module")
def split(draws):
    X, y = build_supervised_dataset(draws)

    return chronological_split(X, y)


@pytest.fixture(scope="module")
def small_builders():
    return {
        "logistic_regression": partial(
            build_logistic_model,
            C=0.0001,
        ),
        "random_forest": partial(
            build_random_forest_model,
            n_estimators=8,
            max_depth=3,
            min_samples_leaf=2,
            n_jobs=1,
        ),
        "xgboost": partial(
            build_xgboost_model,
            n_estimators=5,
            max_depth=1,
            min_child_weight=1,
            reg_lambda=1,
            n_jobs=1,
        ),
    }


@pytest.fixture(scope="module")
def summary(split, small_builders):
    return compare_models(
        split.train,
        split.validation,
        small_builders,
    )


def test_selected_configurations():
    builders = selected_model_builders()

    assert set(builders) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }

    assert builders["logistic_regression"].keywords["C"] == 0.0001
    assert builders["random_forest"].keywords["max_depth"] == 3
    assert builders["xgboost"].keywords["max_depth"] == 1


def test_expected_models(summary):
    assert len(summary) == 5
    assert summary["model"].is_unique

    assert set(summary["model"]) == {
        "uniform",
        "historical_frequency",
        "logistic_regression",
        "random_forest",
        "xgboost",
    }


def test_model_ranking(summary):
    assert summary["val_log_loss"].is_monotonic_increasing

    np.testing.assert_array_equal(
        summary["rank"],
        np.arange(1, 6),
    )


def test_partition_sizes(summary):
    assert (summary["training_observations"] == 70).all()
    assert (summary["validation_observations"] == 15).all()


def test_finite_metrics(summary):
    numeric = summary.select_dtypes(include="number")

    assert np.isfinite(numeric.to_numpy()).all()


def test_metric_bounds(summary):
    assert summary["val_log_loss"].ge(0).all()
    assert summary["val_brier"].between(0, 2).all()

    assert summary["val_digit_accuracy"].between(0, 1).all()
    assert summary["val_exact_accuracy"].between(0, 1).all()


def test_uniform_baseline(summary):
    row = summary.set_index("model").loc["uniform"]

    assert np.isclose(row["val_log_loss"], np.log(10))
    assert np.isclose(row["val_brier"], 0.9)
    assert np.isclose(row["uniform_improvement"], 0)


def test_historical_baseline_uses_training(split, summary):
    probabilities = historical_frequency_probabilities(
        split.train.y,
        len(split.validation.X),
        alpha=1.0,
    )

    expected = evaluate_predictions(
        split.validation.y,
        probabilities,
    )

    actual = summary.set_index("model").loc["historical_frequency"]

    assert np.isclose(
        actual["val_log_loss"],
        expected.log_loss,
    )


def test_derived_metrics(summary):
    np.testing.assert_allclose(
        summary["generalization_gap"],
        summary["val_log_loss"] - summary["train_log_loss"],
    )

    np.testing.assert_allclose(
        summary["uniform_improvement"],
        np.log(10) - summary["val_log_loss"],
    )


def test_experiment_reproducibility(
    split,
    small_builders,
    summary,
):
    repeated = compare_models(
        split.train,
        split.validation,
        small_builders,
    )

    pd.testing.assert_frame_equal(summary, repeated)


def test_baselines_only(split):
    result = compare_models(
        split.train,
        split.validation,
        model_builders={},
    )

    assert len(result) == 2

    assert set(result["model"]) == {
        "uniform",
        "historical_frequency",
    }


def test_reserved_test_outcomes_do_not_affect_validation(
    draws,
    small_builders,
    monkeypatch,
):
    monkeypatch.setattr(
        "drawiq.experiments.selected_model_builders",
        lambda: small_builders,
    )

    original = run_validation_experiment(draws)

    modified = draws.copy(deep=True)

    modified.loc[85:, "winning_number"] = "999"

    modified.loc[
        85:,
        ["digit_1", "digit_2", "digit_3"],
    ] = 9

    repeated = run_validation_experiment(modified)

    pd.testing.assert_frame_equal(original, repeated)


@pytest.mark.parametrize(
    "name",
    ["uniform", "historical_frequency"],
)
def test_reserved_model_names(split, name):
    with pytest.raises(ValueError, match="conflict"):
        compare_models(
            split.train,
            split.validation,
            model_builders={
                name: build_logistic_model,
            },
        )


def test_reversed_partitions_rejected(split):
    with pytest.raises(ValueError, match="precede"):
        compare_models(
            split.validation,
            split.train,
            model_builders={},
        )


def test_overlapping_partitions_rejected(split):
    with pytest.raises(ValueError, match="precede"):
        compare_models(
            split.train,
            split.train,
            model_builders={},
        )


def test_misaligned_targets_rejected(split):
    invalid = DatasetPartition(
        X=split.train.X,
        y=split.train.y.iloc[::-1],
    )

    with pytest.raises(ValueError, match="aligned"):
        compare_models(
            invalid,
            split.validation,
            model_builders={},
        )


def test_empty_partition_rejected(split):
    invalid = DatasetPartition(
        X=split.train.X.iloc[:0],
        y=split.train.y.iloc[:0],
    )

    with pytest.raises(ValueError, match="empty"):
        compare_models(
            invalid,
            split.validation,
            model_builders={},
        )


def test_misaligned_feature_columns_rejected(split):
    invalid = DatasetPartition(
        X=split.validation.X.iloc[:, ::-1],
        y=split.validation.y,
    )

    with pytest.raises(ValueError, match="columns"):
        compare_models(
            split.train,
            invalid,
            model_builders={},
        )


def test_experiment_does_not_modify_inputs(
    split,
    small_builders,
):
    train_X = split.train.X.copy(deep=True)
    train_y = split.train.y.copy(deep=True)

    val_X = split.validation.X.copy(deep=True)
    val_y = split.validation.y.copy(deep=True)

    compare_models(
        split.train,
        split.validation,
        small_builders,
    )

    pd.testing.assert_frame_equal(split.train.X, train_X)
    pd.testing.assert_frame_equal(split.train.y, train_y)

    pd.testing.assert_frame_equal(split.validation.X, val_X)
    pd.testing.assert_frame_equal(split.validation.y, val_y)
