"""Load and standardize historical Pick 3 draw records."""

from pathlib import Path

import pandas as pd

COLUMN_MAP = {
    "Date": "draw_date",
    "Draw": "draw_session",
    "Winning number": "winning_number",
    "Digit 1": "digit_1",
    "Digit 2": "digit_2",
    "Digit 3": "digit_3",
}

OUTPUT_COLUMNS = [
    "state",
    "draw_date",
    "draw_session",
    "winning_number",
    "digit_1",
    "digit_2",
    "digit_3",
]


def load_maryland_pick3(file_path: str | Path) -> pd.DataFrame:
    """Read Maryland Pick 3 results from the source Excel workbook."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_excel(
        file_path,
        sheet_name="Maryland Pick 3 results",
        dtype={"Winning number": str},
    )

    missing_columns = set(COLUMN_MAP) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)

    df["state"] = "MD"
    df["draw_date"] = pd.to_datetime(df["draw_date"], format="%Y-%m-%d", errors="raise")
    df["draw_session"] = df["draw_session"].str.strip().str.lower()
    df["winning_number"] = df["winning_number"].str.strip().str.zfill(3)

    session_order = {"midday": 0, "evening": 1}
    df["_session_order"] = df["draw_session"].map(session_order)

    df = df.sort_values(["draw_date", "_session_order"]).reset_index(drop=True)

    return df[OUTPUT_COLUMNS]
