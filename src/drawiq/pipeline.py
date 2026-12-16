"""Process historical Pick 3 datasets."""

import argparse
from pathlib import Path

import pandas as pd

from drawiq.ingestion import load_maryland_pick3
from drawiq.validation import validate_draws


def process_maryland_pick3(
    input_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """Load, validate and export Maryland Pick 3 records."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different.")

    df = load_maryland_pick3(input_path)
    validate_draws(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_path,
        index=False,
        date_format="%Y-%m-%d",
    )

    return df


def main() -> None:
    """Run the historical data processing pipeline."""
    parser = argparse.ArgumentParser(
        description="Process Maryland Pick 3 historical results."
    )

    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()

    df = process_maryland_pick3(args.input, args.output)

    print(f"Processed records: {len(df):,}")
    print(f"Start date: {df['draw_date'].min():%Y-%m-%d}")
    print(f"End date: {df['draw_date'].max():%Y-%m-%d}")
    print(f"Output file: {args.output}")


if __name__ == "__main__":
    main()
