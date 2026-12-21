"""Tests for exploratory analysis visualizations."""

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.image import imread

from drawiq.visualization import (
    plot_overall_digit_frequency,
    plot_positional_digit_frequency,
    plot_session_digit_frequency,
    plot_winning_number_frequency,
    plot_yearly_digit_frequency,
    plot_yearly_draw_counts,
)


@pytest.fixture
def sample_draws():
    """Create a small dataset spanning two calendar years."""
    return pd.DataFrame(
        {
            "state": ["MD", "MD", "MD", "MD"],
            "draw_date": pd.to_datetime(
                [
                    "2025-12-31",
                    "2025-12-31",
                    "2026-01-01",
                    "2026-01-01",
                ]
            ),
            "draw_session": [
                "midday",
                "evening",
                "midday",
                "evening",
            ],
            "winning_number": ["007", "123", "456", "789"],
            "digit_1": [0, 1, 4, 7],
            "digit_2": [0, 2, 5, 8],
            "digit_3": [7, 3, 6, 9],
        }
    )


PLOT_FUNCTIONS = [
    plot_overall_digit_frequency,
    plot_positional_digit_frequency,
    plot_session_digit_frequency,
    plot_winning_number_frequency,
    plot_yearly_digit_frequency,
    plot_yearly_draw_counts,
]


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_plot_creates_valid_png(sample_draws, tmp_path, plot_function):
    output = tmp_path / "figure.png"

    plot_function(sample_draws, output)

    assert output.is_file()
    assert output.stat().st_size > 0

    image = imread(output)

    assert image.ndim == 3
    assert image.shape[0] > 0
    assert image.shape[1] > 0


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_plot_closes_figure(sample_draws, tmp_path, plot_function):
    before = set(plt.get_fignums())

    plot_function(sample_draws, tmp_path / "figure.png")

    after = set(plt.get_fignums())

    assert before == after
