"""Generate exploratory analysis reports."""

import argparse
from pathlib import Path

from drawiq.analysis import load_processed_draws
from drawiq.visualization import (
    plot_overall_digit_frequency,
    plot_positional_digit_frequency,
    plot_session_digit_frequency,
    plot_winning_number_frequency,
    plot_yearly_digit_frequency,
    plot_yearly_draw_counts,
)


def generate_figures(
    input_path: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Generate all exploratory figures from processed draws."""
    df = load_processed_draws(input_path)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plots = {
        "overall_digit_frequency.png": plot_overall_digit_frequency,
        "positional_digit_frequency.png": plot_positional_digit_frequency,
        "winning_number_frequency.png": plot_winning_number_frequency,
        "session_digit_frequency.png": plot_session_digit_frequency,
        "yearly_draw_counts.png": plot_yearly_draw_counts,
        "yearly_digit_frequency.png": plot_yearly_digit_frequency,
    }

    generated = []

    for filename, plot_function in plots.items():
        output_path = output_dir / filename
        plot_function(df, output_path)
        generated.append(output_path)

    return generated


def main() -> None:
    """Run the exploratory figure generation pipeline."""
    parser = argparse.ArgumentParser(description="Generate exploratory Pick 3 figures.")

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the processed CSV dataset.",
    )

    parser.add_argument(
        "--output-dir",
        default=Path("reports/figures"),
        type=Path,
        help="Directory for generated figures.",
    )

    args = parser.parse_args()

    generated = generate_figures(
        args.input,
        args.output_dir,
    )

    print(f"Generated {len(generated)} figures.")

    for path in generated:
        print(f"  {path}")


if __name__ == "__main__":
    main()
