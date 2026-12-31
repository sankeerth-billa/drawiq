"""Evaluate probabilistic predictions for Pick 3 research."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

DIGIT_TARGETS = (
    "target_digit_1",
    "target_digit_2",
    "target_digit_3",
)


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregate probability and classification metrics."""

    observations: int
    log_loss: float
    brier_score: float
    digit_accuracy: float
    exact_accuracy: float


def validate_predictions(
    y: pd.DataFrame,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate target digits and predicted probabilities."""

    missing = set(DIGIT_TARGETS) - set(y.columns)

    if missing:
        raise ValueError(f"Missing target columns: {sorted(missing)}")

    if y.empty:
        raise ValueError("Targets must not be empty.")

    targets = y[list(DIGIT_TARGETS)]

    for column in DIGIT_TARGETS:
        if not pd.api.types.is_integer_dtype(targets[column]):
            raise ValueError("Target digits must be integers.")

    if targets.isna().any().any():
        raise ValueError("Targets contain missing values.")

    if not targets.apply(lambda column: column.between(0, 9)).all().all():
        raise ValueError("Target digits must be between 0 and 9.")

    actual = targets.to_numpy(dtype=int)
    predicted = np.asarray(probabilities, dtype=float)

    expected_shape = (len(y), 3, 10)

    if predicted.shape != expected_shape:
        raise ValueError(f"Expected probability shape {expected_shape}.")

    if not np.isfinite(predicted).all():
        raise ValueError("Probabilities must be finite.")

    if ((predicted < 0) | (predicted > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    if not np.allclose(
        predicted.sum(axis=2),
        1.0,
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError("Probability distributions must sum to one.")

    return actual, predicted


def evaluate_predictions(
    y: pd.DataFrame,
    probabilities: np.ndarray,
) -> EvaluationResult:
    """Calculate probability and classification metrics."""

    actual, predicted = validate_predictions(
        y,
        probabilities,
    )

    true_probabilities = np.take_along_axis(
        predicted,
        actual[..., None],
        axis=2,
    ).squeeze(axis=2)

    epsilon = np.finfo(float).eps

    log_loss = -np.log(np.clip(true_probabilities, epsilon, 1.0)).mean()

    one_hot = np.eye(10)[actual]

    brier_score = np.square(predicted - one_hot).sum(axis=2).mean()

    predicted_digits = predicted.argmax(axis=2)

    correct = predicted_digits == actual

    digit_accuracy = correct.mean()
    exact_accuracy = correct.all(axis=1).mean()

    return EvaluationResult(
        observations=len(y),
        log_loss=float(log_loss),
        brier_score=float(brier_score),
        digit_accuracy=float(digit_accuracy),
        exact_accuracy=float(exact_accuracy),
    )
