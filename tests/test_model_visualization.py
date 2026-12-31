"""Tests for machine learning comparison visualizations."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from drawiq.model_visualization import generate_model_figures


@pytest.fixture
def summary():
    """Create synthetic model comparison results."""

    return pd.DataFrame(
        {
            "model": [
                "uniform",
                "historical_frequency",
                "logistic_regression",
                "random_forest",
                "xgboost",
            ],
            "train_log_loss": [
                2.302585,
                2.302194,
                2.290582,
                2.287680,
                2.290695,
            ],
            "val_log_loss": [
                2.302585,
                2.303055,
                2.303930,
                2.303177,
                2.303743,
            ],
            "val_brier": [
                0.900000,
                0.900094,
                0.900272,
                0.900119,
                0.900234,
            ],
            "val_digit_accuracy": [
                0.099963,
                0.101791,
                0.102887,
                0.096491,
                0.097953,
            ],
            "val_exact_accuracy": [
                0.000548,
                0.001645,
                0.000548,
                0.001645,
                0.000548,
            ],
        }
    )


@pytest.fixture
def figures(summary, tmp_path):
    return generate_model_figures(summary, tmp_path)


def test_figure_count(figures):
    assert len(figures) == 4


def test_expected_filenames(figures):
    assert {path.name for path in figures} == {
        "model_log_loss_comparison.png",
        "model_brier_comparison.png",
        "model_generalization_gap.png",
        "model_accuracy_comparison.png",
    }


def test_files_exist(figures):
    assert all(path.is_file() for path in figures)


def test_files_are_nonempty(figures):
    assert all(path.stat().st_size > 0 for path in figures)


def test_valid_png_files(figures):
    for path in figures:
        with path.open("rb") as file:
            assert file.read(8) == b"\x89PNG\r\n\x1a\n"


def test_output_directory_created(summary, tmp_path):
    directory = tmp_path / "nested" / "figures"

    generate_model_figures(summary, directory)

    assert directory.is_dir()


def test_figures_are_closed(summary, tmp_path):
    before = set(plt.get_fignums())

    generate_model_figures(summary, tmp_path)

    assert set(plt.get_fignums()) == before


def test_input_not_modified(summary, tmp_path):
    original = summary.copy(deep=True)

    generate_model_figures(summary, tmp_path)

    pd.testing.assert_frame_equal(summary, original)


def test_unsorted_results(summary, tmp_path):
    shuffled = summary.sample(
        frac=1,
        random_state=42,
    )

    figures = generate_model_figures(
        shuffled,
        tmp_path,
    )

    assert len(figures) == 4


def test_model_beating_uniform(summary, tmp_path):
    summary.loc[
        summary["model"] == "random_forest",
        "val_log_loss",
    ] = 2.29

    figures = generate_model_figures(
        summary,
        tmp_path,
    )

    assert len(figures) == 4


def test_unknown_model_name(summary, tmp_path):
    summary.loc[4, "model"] = "custom_model"

    figures = generate_model_figures(
        summary,
        tmp_path,
    )

    assert len(figures) == 4


def test_missing_column(summary, tmp_path):
    invalid = summary.drop(columns="val_log_loss")

    with pytest.raises(ValueError, match="Missing result"):
        generate_model_figures(invalid, tmp_path)


def test_empty_summary(summary, tmp_path):
    with pytest.raises(ValueError, match="empty"):
        generate_model_figures(
            summary.iloc[:0],
            tmp_path,
        )


def test_duplicate_models(summary, tmp_path):
    summary.loc[1, "model"] = "uniform"

    with pytest.raises(ValueError, match="unique"):
        generate_model_figures(summary, tmp_path)


def test_missing_model_name(summary, tmp_path):
    summary.loc[1, "model"] = None

    with pytest.raises(ValueError, match="missing"):
        generate_model_figures(summary, tmp_path)


def test_missing_uniform_baseline(summary, tmp_path):
    invalid = summary[summary["model"] != "uniform"]

    with pytest.raises(ValueError, match="Uniform"):
        generate_model_figures(invalid, tmp_path)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_metrics(summary, tmp_path, value):
    summary.loc[1, "val_log_loss"] = value

    with pytest.raises(ValueError, match="finite"):
        generate_model_figures(summary, tmp_path)
