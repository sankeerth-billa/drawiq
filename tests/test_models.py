"""Tests for supervised digit classification models."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from drawiq.feature_pipeline import build_supervised_dataset
from drawiq.metrics import DIGIT_TARGETS, evaluate_predictions
from drawiq.models import (
    build_logistic_model,
    build_random_forest_model,
    build_xgboost_model,
    fit_digit_model,
    predict_digit_probabilities,
)


@pytest.fixture(scope="module")
def dataset():
    """Generate synthetic chronological observations."""
    rng = np.random.default_rng(42)

    n = 100
    digits = np.column_stack(
        [rng.permutation(np.tile(np.arange(10), 10)) for _ in range(3)]
    )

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

    return build_supervised_dataset(draws)


@pytest.fixture(scope="module")
def fitted_model(dataset):
    X, y = dataset

    return fit_digit_model(
        build_logistic_model(C=0.0001),
        X.iloc[:80],
        y.iloc[:80],
    )


def test_model_pipeline():
    model = build_logistic_model()

    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "classifier" in model.named_steps


def test_regularization_configuration():
    model = build_logistic_model(C=0.0001)

    classifier = model.named_steps["classifier"].estimator
    parameters = classifier.get_params()

    if "alpha" in parameters:
        assert np.isclose(parameters["alpha"], 10000)
    else:
        assert np.isclose(parameters["C"], 0.0001)


def test_three_classifiers(fitted_model):
    classifiers = fitted_model.named_steps["classifier"].estimators_

    assert len(classifiers) == 3


def test_training_class_labels(fitted_model):
    classifiers = fitted_model.named_steps["classifier"].estimators_

    for classifier in classifiers:
        np.testing.assert_array_equal(
            classifier.classes_,
            np.arange(10),
        )


def test_probability_shape(dataset, fitted_model):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_model,
        X.iloc[80:],
    )

    assert probabilities.shape == (20, 3, 10)


def test_probability_normalization(dataset, fitted_model):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_model,
        X.iloc[80:],
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=2),
        1.0,
    )


def test_probability_bounds(dataset, fitted_model):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_model,
        X.iloc[80:],
    )

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_metric_compatibility(dataset, fitted_model):
    X, y = dataset

    probabilities = predict_digit_probabilities(
        fitted_model,
        X.iloc[80:],
    )

    result = evaluate_predictions(
        y.iloc[80:],
        probabilities,
    )

    assert result.observations == 20
    assert np.isfinite(result.log_loss)
    assert 0 <= result.brier_score <= 2
    assert 0 <= result.digit_accuracy <= 1
    assert 0 <= result.exact_accuracy <= 1


def test_missing_class_alignment(dataset):
    X, y = dataset

    targets = y.iloc[:80].copy()

    for column in DIGIT_TARGETS:
        targets[column] = np.where(
            targets[column] % 2 == 0,
            2,
            7,
        )

    model = fit_digit_model(
        build_logistic_model(),
        X.iloc[:80],
        targets,
    )

    probabilities = predict_digit_probabilities(
        model,
        X.iloc[80:],
    )

    absent = [0, 1, 3, 4, 5, 6, 8, 9]

    assert (probabilities[:, :, absent] == 0).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=2),
        1.0,
    )


def test_model_reproducibility(dataset, fitted_model):
    X, y = dataset

    second = fit_digit_model(
        build_logistic_model(C=0.0001),
        X.iloc[:80],
        y.iloc[:80],
    )

    first_probabilities = predict_digit_probabilities(
        fitted_model,
        X.iloc[80:],
    )

    second_probabilities = predict_digit_probabilities(
        second,
        X.iloc[80:],
    )

    np.testing.assert_allclose(
        first_probabilities,
        second_probabilities,
    )


def test_training_inputs_unchanged(dataset):
    X, y = dataset

    X_train = X.iloc[:80].copy()
    y_train = y.iloc[:80].copy()

    original_X = X_train.copy(deep=True)
    original_y = y_train.copy(deep=True)

    fit_digit_model(
        build_logistic_model(),
        X_train,
        y_train,
    )

    pd.testing.assert_frame_equal(X_train, original_X)
    pd.testing.assert_frame_equal(y_train, original_y)


def test_misaligned_targets(dataset):
    X, y = dataset

    with pytest.raises(ValueError, match="aligned"):
        fit_digit_model(
            build_logistic_model(),
            X,
            y.iloc[::-1],
        )


def test_missing_target_column(dataset):
    X, y = dataset

    invalid = y.drop(columns=["target_digit_1"])

    with pytest.raises(ValueError):
        fit_digit_model(build_logistic_model(), X, invalid)


def test_empty_training_data(dataset):
    X, y = dataset

    with pytest.raises(ValueError):
        fit_digit_model(
            build_logistic_model(),
            X.iloc[:0],
            y.iloc[:0],
        )


def test_noninteger_targets(dataset):
    X, y = dataset

    invalid = y.copy()

    invalid["target_digit_1"] = invalid["target_digit_1"].astype(float)

    invalid.iloc[0, invalid.columns.get_loc("target_digit_1")] = 1.5

    with pytest.raises(ValueError):
        fit_digit_model(build_logistic_model(), X, invalid)


def test_missing_target_values(dataset):
    X, y = dataset

    invalid = y.copy()

    invalid["target_digit_1"] = invalid["target_digit_1"].astype("Int64")

    invalid.loc[invalid.index[0], "target_digit_1"] = pd.NA

    with pytest.raises(ValueError):
        fit_digit_model(build_logistic_model(), X, invalid)


@pytest.mark.parametrize("digit", [-1, 10])
def test_invalid_target_range(dataset, digit):
    X, y = dataset

    invalid = y.copy()

    invalid.loc[
        invalid.index[0],
        "target_digit_1",
    ] = digit

    with pytest.raises(ValueError):
        fit_digit_model(build_logistic_model(), X, invalid)


def test_constant_target(dataset):
    X, y = dataset

    invalid = y.copy()
    invalid["target_digit_1"] = 5

    with pytest.raises(ValueError):
        fit_digit_model(build_logistic_model(), X, invalid)


def test_empty_prediction_features(dataset, fitted_model):
    X, _ = dataset

    with pytest.raises(ValueError):
        predict_digit_probabilities(
            fitted_model,
            X.iloc[:0],
        )


@pytest.mark.parametrize("C", [0, -1, np.nan, np.inf])
def test_invalid_regularization(C):
    with pytest.raises(ValueError):
        build_logistic_model(C=C)


@pytest.fixture(scope="module")
def fitted_forest(dataset):
    X, y = dataset

    model = build_random_forest_model(
        n_estimators=12,
        max_depth=3,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )

    return fit_digit_model(
        model,
        X.iloc[:80],
        y.iloc[:80],
    )


def test_random_forest_pipeline():
    model = build_random_forest_model()

    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "classifier" in model.named_steps


def test_random_forest_configuration():
    model = build_random_forest_model()

    classifier = model.named_steps["classifier"].estimator

    parameters = classifier.get_params()

    assert parameters["n_estimators"] == 200
    assert parameters["max_depth"] == 6
    assert parameters["min_samples_leaf"] == 50
    assert parameters["max_features"] == "sqrt"
    assert parameters["random_state"] == 42
    assert parameters["bootstrap"] is True


def test_random_forest_classifier_count(fitted_forest):
    classifiers = fitted_forest.named_steps["classifier"].estimators_

    assert len(classifiers) == 3


def test_random_forest_tree_count(fitted_forest):
    classifiers = fitted_forest.named_steps["classifier"].estimators_

    for classifier in classifiers:
        assert len(classifier.estimators_) == 12


def test_random_forest_depth_limit(fitted_forest):
    classifiers = fitted_forest.named_steps["classifier"].estimators_

    for classifier in classifiers:
        for tree in classifier.estimators_:
            assert tree.get_depth() <= 3


def test_random_forest_probability_shape(
    dataset,
    fitted_forest,
):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_forest,
        X.iloc[80:],
    )

    assert probabilities.shape == (20, 3, 10)


def test_random_forest_probability_normalization(
    dataset,
    fitted_forest,
):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_forest,
        X.iloc[80:],
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=2),
        1.0,
    )


def test_random_forest_probability_bounds(
    dataset,
    fitted_forest,
):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_forest,
        X.iloc[80:],
    )

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_random_forest_metric_compatibility(
    dataset,
    fitted_forest,
):
    X, y = dataset

    probabilities = predict_digit_probabilities(
        fitted_forest,
        X.iloc[80:],
    )

    result = evaluate_predictions(
        y.iloc[80:],
        probabilities,
    )

    assert result.observations == 20
    assert np.isfinite(result.log_loss)
    assert 0 <= result.brier_score <= 2
    assert 0 <= result.digit_accuracy <= 1
    assert 0 <= result.exact_accuracy <= 1


def test_random_forest_reproducibility(
    dataset,
    fitted_forest,
):
    X, y = dataset

    second = build_random_forest_model(
        n_estimators=12,
        max_depth=3,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )

    fit_digit_model(
        second,
        X.iloc[:80],
        y.iloc[:80],
    )

    first_probabilities = predict_digit_probabilities(
        fitted_forest,
        X.iloc[80:],
    )

    second_probabilities = predict_digit_probabilities(
        second,
        X.iloc[80:],
    )

    np.testing.assert_allclose(
        first_probabilities,
        second_probabilities,
    )


def test_random_forest_missing_class_alignment(dataset):
    X, y = dataset

    targets = y.iloc[:80].copy()

    for column in DIGIT_TARGETS:
        targets[column] = np.where(
            targets[column] % 2 == 0,
            2,
            7,
        )

    model = build_random_forest_model(
        n_estimators=12,
        max_depth=3,
        min_samples_leaf=2,
        n_jobs=1,
    )

    fit_digit_model(
        model,
        X.iloc[:80],
        targets,
    )

    probabilities = predict_digit_probabilities(
        model,
        X.iloc[80:],
    )

    absent = [0, 1, 3, 4, 5, 6, 8, 9]

    assert (probabilities[:, :, absent] == 0).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=2),
        1.0,
    )


def test_random_forest_feature_importance(fitted_forest):
    classifiers = fitted_forest.named_steps["classifier"].estimators_

    for classifier in classifiers:
        importance = classifier.feature_importances_

        assert importance.shape == (438,)
        assert np.isfinite(importance).all()
        assert (importance >= 0).all()
        assert np.isclose(importance.sum(), 1.0)


@pytest.fixture(scope="module")
def fitted_xgboost(dataset):
    X, y = dataset

    model = build_xgboost_model(
        n_estimators=8,
        max_depth=2,
        learning_rate=0.1,
        min_child_weight=1,
        reg_lambda=1,
        random_state=42,
        n_jobs=1,
    )

    return fit_digit_model(
        model,
        X.iloc[:80],
        y.iloc[:80],
    )


def test_xgboost_pipeline():
    model = build_xgboost_model()

    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "classifier" in model.named_steps


def test_xgboost_configuration():
    model = build_xgboost_model()

    classifier = model.named_steps["classifier"].estimator

    parameters = classifier.get_params()

    assert parameters["n_estimators"] == 100
    assert parameters["max_depth"] == 2
    assert parameters["learning_rate"] == 0.03
    assert parameters["min_child_weight"] == 50
    assert parameters["reg_lambda"] == 100
    assert parameters["objective"] == "multi:softprob"
    assert parameters["num_class"] == 10
    assert parameters["random_state"] == 42


def test_xgboost_classifier_count(fitted_xgboost):
    classifiers = fitted_xgboost.named_steps["classifier"].estimators_

    assert len(classifiers) == 3


def test_xgboost_class_labels(fitted_xgboost):
    classifiers = fitted_xgboost.named_steps["classifier"].estimators_

    for classifier in classifiers:
        np.testing.assert_array_equal(
            classifier.classes_,
            np.arange(10),
        )


def test_xgboost_boosting_rounds(fitted_xgboost):
    classifiers = fitted_xgboost.named_steps["classifier"].estimators_

    for classifier in classifiers:
        booster = classifier.get_booster()

        assert booster.num_boosted_rounds() == 8


def test_xgboost_probability_shape(
    dataset,
    fitted_xgboost,
):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_xgboost,
        X.iloc[80:],
    )

    assert probabilities.shape == (20, 3, 10)


def test_xgboost_probability_normalization(
    dataset,
    fitted_xgboost,
):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_xgboost,
        X.iloc[80:],
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=2),
        1.0,
        rtol=0,
        atol=1e-8,
    )


def test_xgboost_probability_bounds(
    dataset,
    fitted_xgboost,
):
    X, _ = dataset

    probabilities = predict_digit_probabilities(
        fitted_xgboost,
        X.iloc[80:],
    )

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_xgboost_metric_compatibility(
    dataset,
    fitted_xgboost,
):
    X, y = dataset

    probabilities = predict_digit_probabilities(
        fitted_xgboost,
        X.iloc[80:],
    )

    result = evaluate_predictions(
        y.iloc[80:],
        probabilities,
    )

    assert result.observations == 20
    assert np.isfinite(result.log_loss)
    assert 0 <= result.brier_score <= 2
    assert 0 <= result.digit_accuracy <= 1
    assert 0 <= result.exact_accuracy <= 1


def test_xgboost_reproducibility(
    dataset,
    fitted_xgboost,
):
    X, y = dataset

    second = build_xgboost_model(
        n_estimators=8,
        max_depth=2,
        learning_rate=0.1,
        min_child_weight=1,
        reg_lambda=1,
        random_state=42,
        n_jobs=1,
    )

    fit_digit_model(
        second,
        X.iloc[:80],
        y.iloc[:80],
    )

    first_probabilities = predict_digit_probabilities(
        fitted_xgboost,
        X.iloc[80:],
    )

    second_probabilities = predict_digit_probabilities(
        second,
        X.iloc[80:],
    )

    np.testing.assert_allclose(
        first_probabilities,
        second_probabilities,
    )


def test_xgboost_missing_classes_rejected(dataset):
    X, y = dataset

    invalid = y.iloc[:80].copy()

    invalid["target_digit_1"] = invalid["target_digit_1"] % 9

    model = build_xgboost_model(
        n_estimators=8,
        n_jobs=1,
    )

    with pytest.raises(
        ValueError,
        match="all ten digit classes",
    ):
        fit_digit_model(
            model,
            X.iloc[:80],
            invalid,
        )


def test_xgboost_training_inputs_unchanged(dataset):
    X, y = dataset

    X_train = X.iloc[:80].copy()
    y_train = y.iloc[:80].copy()

    original_X = X_train.copy(deep=True)
    original_y = y_train.copy(deep=True)

    model = build_xgboost_model(
        n_estimators=8,
        max_depth=2,
        min_child_weight=1,
        reg_lambda=1,
        n_jobs=1,
    )

    fit_digit_model(model, X_train, y_train)

    pd.testing.assert_frame_equal(
        X_train,
        original_X,
    )

    pd.testing.assert_frame_equal(
        y_train,
        original_y,
    )
