"""Reproducible validation experiments for Pick 3 models."""

from collections.abc import Callable, Mapping
from functools import partial

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from drawiq.baselines import (
    historical_frequency_probabilities,
    uniform_probabilities,
)
from drawiq.feature_pipeline import build_supervised_dataset
from drawiq.metrics import evaluate_predictions
from drawiq.models import (
    build_logistic_model,
    build_random_forest_model,
    build_xgboost_model,
    fit_digit_model,
    predict_digit_probabilities,
)
from drawiq.splitting import (
    DatasetPartition,
    chronological_split,
)


def selected_model_builders() -> dict[str, Callable[[], Pipeline]]:
    """Return the selected validation model configurations."""

    return {
        "logistic_regression": partial(
            build_logistic_model,
            C=0.0001,
            max_iter=1000,
        ),
        "random_forest": partial(
            build_random_forest_model,
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=50,
            random_state=42,
            n_jobs=2,
        ),
        "xgboost": partial(
            build_xgboost_model,
            n_estimators=100,
            max_depth=1,
            learning_rate=0.03,
            min_child_weight=50,
            reg_lambda=100,
            random_state=42,
            n_jobs=2,
        ),
    }


def compare_models(
    train: DatasetPartition,
    validation: DatasetPartition,
    model_builders: Mapping[str, Callable[[], Pipeline]] | None = None,
) -> pd.DataFrame:
    """Train and compare models using chronological partitions."""

    for partition in (train, validation):
        if partition.X.empty or partition.y.empty:
            raise ValueError("Partitions must not be empty.")

        if not partition.X.index.equals(partition.y.index):
            raise ValueError("Features and targets are not aligned.")

        if (
            not partition.X.index.is_unique
            or not partition.X.index.is_monotonic_increasing
        ):
            raise ValueError("Draw slots must be unique and chronological.")

    if train.X.index.max() >= validation.X.index.min():
        raise ValueError("Training must precede validation.")

    if not train.X.columns.equals(validation.X.columns):
        raise ValueError("Feature columns are not aligned.")

    if model_builders is None:
        model_builders = selected_model_builders()

    reserved_names = {"uniform", "historical_frequency"}

    if reserved_names.intersection(model_builders):
        raise ValueError("Model names conflict with baselines.")

    results = []

    def record_result(
        name,
        train_probabilities,
        validation_probabilities,
    ):
        train_result = evaluate_predictions(
            train.y,
            train_probabilities,
        )

        val_result = evaluate_predictions(
            validation.y,
            validation_probabilities,
        )

        results.append(
            {
                "model": name,
                "training_observations": len(train.X),
                "validation_observations": len(validation.X),
                "train_log_loss": train_result.log_loss,
                "val_log_loss": val_result.log_loss,
                "val_brier": val_result.brier_score,
                "val_digit_accuracy": val_result.digit_accuracy,
                "val_exact_accuracy": val_result.exact_accuracy,
                "generalization_gap": (val_result.log_loss - train_result.log_loss),
                "uniform_improvement": (np.log(10) - val_result.log_loss),
            }
        )

    record_result(
        "uniform",
        uniform_probabilities(len(train.X)),
        uniform_probabilities(len(validation.X)),
    )

    record_result(
        "historical_frequency",
        historical_frequency_probabilities(
            train.y,
            len(train.X),
            alpha=1.0,
        ),
        historical_frequency_probabilities(
            train.y,
            len(validation.X),
            alpha=1.0,
        ),
    )

    for name, builder in model_builders.items():
        model = builder()

        fit_digit_model(
            model,
            train.X,
            train.y,
        )

        record_result(
            name,
            predict_digit_probabilities(
                model,
                train.X,
            ),
            predict_digit_probabilities(
                model,
                validation.X,
            ),
        )

    summary = (
        pd.DataFrame(results)
        .sort_values("val_log_loss", kind="stable")
        .reset_index(drop=True)
    )

    summary.insert(
        0,
        "rank",
        np.arange(1, len(summary) + 1),
    )

    return summary


def run_validation_experiment(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Run the complete historical validation experiment."""

    X, y = build_supervised_dataset(df)
    split = chronological_split(X, y)

    return compare_models(
        split.train,
        split.validation,
    )
