"""Construct supervised learning targets for Pick 3 draws."""

import pandas as pd

from drawiq.temporal import build_draw_slots
from drawiq.validation import DIGIT_COLUMNS

TARGET_COLUMNS = [
    "target_digit_1",
    "target_digit_2",
    "target_digit_3",
    "target_outcome",
]


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Extract target labels aligned with chronological draw slots."""
    draws = build_draw_slots(df)

    targets = {
        "draw_slot": draws["draw_slot"].to_numpy(),
    }

    for column in DIGIT_COLUMNS:
        targets[f"target_{column}"] = draws[column].to_numpy()

    targets["target_outcome"] = draws["winning_number"].to_numpy()

    return pd.DataFrame(targets)
