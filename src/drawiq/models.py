"""Supervised classification models for Pick 3 research."""

from inspect import signature

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from drawiq.metrics import DIGIT_TARGETS
from drawiq.preprocessing import build_preprocessor


def build_logistic_model(
    C: float = 0.01,
    max_iter: int = 1000,
) -> Pipeline:
    """Build a regularized multinomial logistic regression pipeline."""

    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be positive and finite.")

    parameters = signature(LogisticRegression).parameters

    regularization = {"alpha": 1.0 / C} if "alpha" in parameters else {"C": C}

    classifier = LogisticRegression(
        solver="lbfgs",
        max_iter=max_iter,
        **regularization,
    )

    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                MultiOutputClassifier(
                    classifier,
                    n_jobs=1,
                ),
            ),
        ]
    )


def fit_digit_model(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.DataFrame,
) -> Pipeline:
    """Fit a model using aligned individual digit targets."""

    if X.empty or y.empty:
        raise ValueError("Training data must not be empty.")

    if not X.index.equals(y.index):
        raise ValueError("Features and targets are not aligned.")

    missing = set(DIGIT_TARGETS) - set(y.columns)

    if missing:
        raise ValueError(f"Missing target columns: {sorted(missing)}")

    targets = y[list(DIGIT_TARGETS)]

    for column in DIGIT_TARGETS:
        values = targets[column]

        if not pd.api.types.is_integer_dtype(values):
            raise ValueError("Target digits must be integers.")

        if values.isna().any():
            raise ValueError("Target digits contain missing values.")

        if not values.between(0, 9).all():
            raise ValueError("Target digits must be between 0 and 9.")

        if values.nunique() < 2:
            raise ValueError("Each digit position requires at least two classes.")

    estimator = model.named_steps["classifier"].estimator

    if isinstance(estimator, XGBClassifier):
        for column in DIGIT_TARGETS:
            if targets[column].nunique() != 10:
                raise ValueError("XGBoost requires all ten digit classes.")

    model.fit(X, targets)

    return model


def predict_digit_probabilities(
    model: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    """Return probabilities aligned with all ten digit classes."""

    if X.empty:
        raise ValueError("Prediction features must not be empty.")

    predictions = model.predict_proba(X)

    classes = model.named_steps["classifier"].classes_

    probabilities = np.zeros(
        (len(X), 3, 10),
        dtype=float,
    )

    for position, (values, labels) in enumerate(zip(predictions, classes, strict=True)):
        probabilities[:, position, np.asarray(labels, dtype=int)] = values

    if not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities must be finite.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities are out of range.")

    totals = probabilities.sum(axis=2, keepdims=True)

    if not np.allclose(totals, 1.0, rtol=0, atol=1e-6):
        raise ValueError("Predicted distributions must sum to one.")

    return probabilities / totals


def build_random_forest_model(
    n_estimators: int = 200,
    max_depth: int | None = 6,
    min_samples_leaf: int = 50,
    random_state: int = 42,
    n_jobs: int = 2,
) -> Pipeline:
    """Build a regularized random forest classification pipeline."""

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        bootstrap=True,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                MultiOutputClassifier(
                    classifier,
                    n_jobs=1,
                ),
            ),
        ]
    )


def build_xgboost_model(
    n_estimators: int = 100,
    max_depth: int = 2,
    learning_rate: float = 0.03,
    min_child_weight: float = 50,
    reg_lambda: float = 100,
    random_state: int = 42,
    n_jobs: int = 2,
) -> Pipeline:
    """Build a regularized gradient boosting classification pipeline."""

    classifier = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        subsample=0.8,
        colsample_bytree=0.5,
        objective="multi:softprob",
        num_class=10,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=0,
    )

    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                MultiOutputClassifier(
                    classifier,
                    n_jobs=1,
                ),
            ),
        ]
    )
