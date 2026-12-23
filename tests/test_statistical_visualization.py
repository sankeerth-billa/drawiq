"""Tests for statistical research visualizations."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from drawiq.statistical_visualization import (
    plot_autocorrelation_heatmap,
    plot_runs_test_statistics,
    plot_significance_summary,
    plot_statistical_p_values,
)

PLOT_FUNCTIONS = [
    plot_statistical_p_values,
    plot_autocorrelation_heatmap,
    plot_runs_test_statistics,
    plot_significance_summary,
]


@pytest.fixture
def synthetic_results():
    """Build representative statistical test results."""
    records = [
        {
            "name": "overall_digit_uniformity",
            "category": "uniformity",
            "p_value": 0.85,
        },
        {
            "name": "digit_1_vs_digit_2",
            "category": "positional_independence",
            "p_value": 0.60,
        },
        {
            "name": "session_vs_digit_1",
            "category": "session_independence",
            "p_value": 0.40,
        },
    ]

    for position in range(1, 4):
        for lag in (1, 2, 7, 14, 30):
            records.append(
                {
                    "name": f"digit_{position}_lag_{lag}",
                    "category": "autocorrelation",
                    "digit_position": f"digit_{position}",
                    "lag": lag,
                    "correlation": position * 0.002 - lag * 0.001,
                    "p_value": 0.02 if lag == 30 else 0.50,
                }
            )

        records.append(
            {
                "name": f"digit_{position}_runs",
                "category": "runs",
                "digit_position": f"digit_{position}",
                "z_statistic": position * 0.3 - 0.6,
                "p_value": 0.75,
            }
        )

    results = pd.DataFrame(records)

    results["alpha"] = 0.05
    results["adjusted_p_value"] = 1.0
    results["raw_significant"] = results["p_value"] < 0.05
    results["adjusted_significant"] = False

    return results


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_plot_creates_valid_png(
    plot_function,
    synthetic_results,
    tmp_path,
):
    output = tmp_path / "figure.png"

    plot_function(synthetic_results, output)

    assert output.is_file()
    assert output.stat().st_size > 0

    with output.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_plot_accepts_string_path(
    plot_function,
    synthetic_results,
    tmp_path,
):
    output = tmp_path / "figure.png"

    plot_function(synthetic_results, str(output))

    assert output.is_file()


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_plot_does_not_modify_results(
    plot_function,
    synthetic_results,
    tmp_path,
):
    original = synthetic_results.copy(deep=True)

    plot_function(
        synthetic_results,
        tmp_path / "figure.png",
    )

    pd.testing.assert_frame_equal(
        synthetic_results,
        original,
    )


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_plot_closes_figure(
    plot_function,
    synthetic_results,
    tmp_path,
):
    before = set(plt.get_fignums())

    plot_function(
        synthetic_results,
        tmp_path / "figure.png",
    )

    after = set(plt.get_fignums())

    assert before == after
