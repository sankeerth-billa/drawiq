"""Visualizations for exploratory Pick 3 analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from drawiq.analysis import (
    overall_digit_frequency,
    positional_digit_frequency,
    session_digit_frequency,
    winning_number_frequency,
    yearly_digit_frequency,
    yearly_draw_counts,
)


def plot_overall_digit_frequency(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Plot observed and expected overall digit frequencies."""
    frequencies = overall_digit_frequency(df)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        frequencies.index,
        frequencies["count"],
        label="Observed",
    )

    ax.axhline(
        frequencies["expected_count"].iloc[0],
        linestyle="--",
        color="black",
        label="Uniform expectation",
    )

    ax.set_title("Overall Digit Frequency")
    ax.set_xlabel("Digit")
    ax.set_ylabel("Observed count")
    ax.set_xticks(range(10))
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_positional_digit_frequency(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Plot digit frequency deviations across positions."""
    frequencies = positional_digit_frequency(df)

    expected = len(df) / 10
    deviations = (frequencies - expected) / expected * 100

    limit = max(abs(deviations.to_numpy()).max(), 1.0)

    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(
        deviations.to_numpy(),
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )

    ax.set_xticks(
        range(3),
        ["Position 1", "Position 2", "Position 3"],
    )
    ax.set_yticks(range(10))
    ax.set_ylabel("Digit")
    ax.set_title("Positional Digit Frequency Deviations")

    for row in range(10):
        for column in range(3):
            value = deviations.iloc[row, column]
            ax.text(
                column,
                row,
                f"{value:+.1f}%",
                ha="center",
                va="center",
                color=("white" if abs(value) > limit * 0.6 else "black"),
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Relative deviation from expected count (%)",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_winning_number_frequency(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Plot the distribution of historical outcome counts."""
    frequencies = winning_number_frequency(df)
    counts = frequencies["count"]

    bins = range(
        int(counts.min()),
        int(counts.max()) + 2,
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        counts,
        bins=bins,
        align="left",
        rwidth=0.85,
        edgecolor="white",
    )

    ax.axvline(
        frequencies["expected_count"].iloc[0],
        color="black",
        linestyle="--",
        label="Expected mean count",
    )

    ax.set_title("Distribution of Pick 3 Outcome Counts")
    ax.set_xlabel("Historical occurrence count")
    ax.set_ylabel("Number of distinct outcomes")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_session_digit_frequency(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Compare digit proportions across draw sessions."""
    frequencies = session_digit_frequency(df) * 100

    fig, ax = plt.subplots(figsize=(11, 6))

    frequencies.plot.bar(ax=ax, width=0.8)

    ax.axhline(
        10,
        color="black",
        linestyle="--",
        label="Uniform expectation",
    )

    ax.set_title("Digit Distribution by Draw Session")
    ax.set_xlabel("Digit")
    ax.set_ylabel("Observed frequency (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_yearly_draw_counts(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Visualize historical dataset coverage by year."""
    counts = yearly_draw_counts(df)

    fig, ax = plt.subplots(figsize=(12, 6))

    counts[["midday", "evening"]].plot.bar(
        ax=ax,
        stacked=True,
        width=0.8,
    )

    ax.set_title("Annual Draw Coverage")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of recorded draws")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_yearly_digit_frequency(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Visualize yearly digit frequency deviations."""
    frequencies = yearly_digit_frequency(df) * 100
    deviations = frequencies.T - 10

    limit = max(abs(deviations.to_numpy()).max(), 0.1)

    fig, ax = plt.subplots(figsize=(15, 7))

    image = ax.imshow(
        deviations.to_numpy(),
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(deviations.columns)),
        deviations.columns,
        rotation=45,
    )

    ax.set_yticks(range(10))
    ax.set_xlabel("Year")
    ax.set_ylabel("Digit")
    ax.set_title("Yearly Digit Frequency Deviations")

    fig.colorbar(
        image,
        ax=ax,
        label="Deviation from 10% (percentage points)",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
