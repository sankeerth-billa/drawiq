"""Visualize statistical research results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_statistical_p_values(
    results: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Compare raw and Holm-adjusted p-values."""
    ordered = results.sort_values("p_value")
    positions = np.arange(len(ordered))

    fig, ax = plt.subplots(figsize=(12, 10))

    ax.scatter(
        ordered["p_value"],
        positions,
        label="Raw p-value",
        color="#D97706",
        s=35,
    )

    ax.scatter(
        ordered["adjusted_p_value"],
        positions,
        label="Holm-adjusted p-value",
        color="#2563EB",
        marker="s",
        s=30,
    )

    ax.axvline(
        ordered["alpha"].iloc[0],
        color="#DC2626",
        linestyle="--",
        label="Significance threshold",
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(ordered["name"])
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.05)
    ax.set_xlabel("p-value")
    ax.set_title("Statistical Hypothesis Tests")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_autocorrelation_heatmap(
    results: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Display lagged correlations by digit position."""
    temporal = results[results["category"] == "autocorrelation"]

    matrix = temporal.pivot(
        index="digit_position",
        columns="lag",
        values="correlation",
    ).sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(10, 4))

    image = ax.imshow(
        matrix.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels([int(lag) for lag in matrix.columns])

    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)

    for row in range(len(matrix.index)):
        for column in range(len(matrix.columns)):
            value = matrix.iloc[row, column]

            ax.text(
                column,
                row,
                f"{value:.4f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.65 else "black",
            )

    ax.set_xlabel("Scheduled draw-slot lag")
    ax.set_ylabel("Digit position")
    ax.set_title("Temporal Autocorrelation")

    fig.colorbar(
        image,
        ax=ax,
        label="Pearson correlation",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_runs_test_statistics(
    results: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Display standardized runs test statistics."""
    runs = results[results["category"] == "runs"]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        runs["digit_position"],
        runs["z_statistic"],
        color="#2563EB",
        width=0.5,
    )

    ax.bar_label(bars, fmt="%.3f", padding=4)

    ax.axhline(0, color="black", linewidth=0.8)

    ax.axhline(
        1.96,
        color="#DC2626",
        linestyle="--",
        label="Unadjusted 5% reference limits",
    )

    ax.axhline(
        -1.96,
        color="#DC2626",
        linestyle="--",
    )

    ax.set_ylabel("Standardized z-statistic")
    ax.set_title("Runs Test Results")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_significance_summary(
    results: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Summarize significance decisions by test category."""
    summary = results.groupby("category").agg(
        total=("name", "count"),
        raw=("raw_significant", "sum"),
        adjusted=("adjusted_significant", "sum"),
    )

    positions = np.arange(len(summary))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    total = ax.bar(
        positions - width,
        summary["total"],
        width,
        label="Total tests",
        color="#94A3B8",
    )

    raw = ax.bar(
        positions,
        summary["raw"],
        width,
        label="Raw significant",
        color="#D97706",
    )

    adjusted = ax.bar(
        positions + width,
        summary["adjusted"],
        width,
        label="Adjusted significant",
        color="#2563EB",
    )

    for bars in (total, raw, adjusted):
        ax.bar_label(bars, padding=3)

    ax.set_xticks(positions)
    ax.set_xticklabels(
        summary.index.str.replace("_", " "),
        rotation=15,
        ha="right",
    )

    ax.set_ylabel("Number of tests")
    ax.set_title("Statistical Significance Summary")
    ax.set_ylim(0, summary["total"].max() + 3)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
