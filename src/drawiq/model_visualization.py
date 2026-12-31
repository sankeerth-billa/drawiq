"""Visualizations for machine learning validation experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_LABELS = {
    "uniform": "Uniform",
    "historical_frequency": "Historical frequency",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}

REQUIRED_COLUMNS = {
    "model",
    "train_log_loss",
    "val_log_loss",
    "val_brier",
    "val_digit_accuracy",
    "val_exact_accuracy",
}


def _prepare_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Validate and order model comparison results."""

    missing = REQUIRED_COLUMNS - set(summary.columns)

    if missing:
        raise ValueError(f"Missing result columns: {sorted(missing)}")

    if summary.empty:
        raise ValueError("Model comparison is empty.")

    if summary["model"].isna().any():
        raise ValueError("Model names contain missing values.")

    if not summary["model"].is_unique:
        raise ValueError("Model names must be unique.")

    numeric = summary[sorted(REQUIRED_COLUMNS - {"model"})].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise ValueError("Model metrics must be finite.")

    if "uniform" not in summary["model"].values:
        raise ValueError("Uniform baseline is required.")

    return (
        summary.sort_values(
            "val_log_loss",
            kind="stable",
        )
        .reset_index(drop=True)
        .copy()
    )


def _save_figure(fig, path: Path) -> Path:
    """Save a figure and release its resources."""

    try:
        fig.savefig(
            path,
            dpi=160,
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)

    return path


def _comparison_chart(
    labels,
    values,
    title,
    xlabel,
    path: Path,
) -> Path:
    """Plot differences from a reference value."""

    fig, ax = plt.subplots(
        figsize=(10, 5),
        layout="constrained",
    )

    values = np.asarray(values, dtype=float)

    values = np.where(
        np.abs(values) < 1e-12,
        0,
        values,
    )

    colors = [
        "#64748b" if value == 0 else "#16a34a" if value < 0 else "#dc2626"
        for value in values
    ]

    bars = ax.barh(
        labels,
        values,
        color=colors,
    )

    ax.axvline(
        0,
        color="#334155",
        linewidth=1,
    )

    ax.bar_label(
        bars,
        labels=[f"{value:+.6f}" for value in values],
        padding=5,
    )

    ax.invert_yaxis()
    ax.margins(x=0.25)

    ax.set_title(title)
    ax.set_xlabel(xlabel)

    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)

    return _save_figure(fig, path)


def generate_model_figures(
    summary: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Generate validation model comparison figures."""

    results = _prepare_summary(summary)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = [MODEL_LABELS.get(name, name) for name in results["model"]]

    uniform = results.set_index("model").loc["uniform"]

    figures = []

    figures.append(
        _comparison_chart(
            labels,
            results["val_log_loss"] - uniform["val_log_loss"],
            "Validation Log Loss Relative to Uniform",
            "Log loss difference (lower is better)",
            output_dir / "model_log_loss_comparison.png",
        )
    )

    figures.append(
        _comparison_chart(
            labels,
            results["val_brier"] - uniform["val_brier"],
            "Validation Brier Score Relative to Uniform",
            "Brier score difference (lower is better)",
            output_dir / "model_brier_comparison.png",
        )
    )

    figures.append(
        _comparison_chart(
            labels,
            results["val_log_loss"] - results["train_log_loss"],
            "Training-to-Validation Generalization Gap",
            "Validation log loss minus training log loss",
            output_dir / "model_generalization_gap.png",
        )
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        sharey=True,
        layout="constrained",
    )

    metrics = [
        (
            "val_digit_accuracy",
            "Individual digit accuracy",
            10.0,
            "#2563eb",
        ),
        (
            "val_exact_accuracy",
            "Exact outcome accuracy",
            0.1,
            "#0d9488",
        ),
    ]

    for ax, (column, title, reference, color) in zip(
        axes,
        metrics,
        strict=True,
    ):
        values = results[column].to_numpy() * 100

        bars = ax.barh(
            labels,
            values,
            color=color,
        )

        ax.axvline(
            reference,
            linestyle="--",
            color="#dc2626",
            label="Uniform independent draw expectation",
        )

        ax.bar_label(
            bars,
            labels=[f"{value:.4f}%" for value in values],
            padding=4,
            fontsize=9,
        )

        ax.set_xlim(
            0,
            max(values.max(), reference) * 1.35,
        )

        ax.set_title(title)
        ax.set_xlabel("Accuracy (%)")

        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.legend(fontsize=8)

    axes[0].invert_yaxis()

    fig.suptitle("Validation Classification Accuracy")

    figures.append(
        _save_figure(
            fig,
            output_dir / "model_accuracy_comparison.png",
        )
    )

    return figures
