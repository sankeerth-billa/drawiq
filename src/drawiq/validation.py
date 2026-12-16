"""Validate standardized Pick 3 draw records."""

import pandas as pd

from drawiq.ingestion import OUTPUT_COLUMNS

DIGIT_COLUMNS = ["digit_1", "digit_2", "digit_3"]
VALID_SESSIONS = {"midday", "evening"}
DRAW_KEY = ["state", "draw_date", "draw_session"]


def validate_draws(df: pd.DataFrame) -> None:
    """Raise ValueError when draw records violate validation rules."""
    missing_columns = set(OUTPUT_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[OUTPUT_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df["state"].astype(str).str.fullmatch(r"[A-Z]{2}").all():
        raise ValueError("Invalid state identifier.")

    if not pd.api.types.is_datetime64_any_dtype(df["draw_date"]):
        raise ValueError("Draw dates must use a datetime data type.")

    if not df["draw_session"].isin(VALID_SESSIONS).all():
        raise ValueError("Invalid draw session.")

    if not df["winning_number"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Winning numbers must be strings.")

    if not df["winning_number"].str.fullmatch(r"[0-9]{3}").all():
        raise ValueError("Winning numbers must contain exactly three digits.")

    for column in DIGIT_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[column]):
            raise ValueError(f"{column} must contain integers.")

        if not df[column].between(0, 9).all():
            raise ValueError(f"{column} contains values outside 0-9.")

    reconstructed = (
        df["digit_1"].astype(str)
        + df["digit_2"].astype(str)
        + df["digit_3"].astype(str)
    )

    if not reconstructed.eq(df["winning_number"]).all():
        raise ValueError("Winning numbers do not match individual digits.")

    if df.duplicated(subset=DRAW_KEY).any():
        raise ValueError("Dataset contains duplicate draws.")
