"""Construct time-aware features for historical Pick 3 draws."""

from collections.abc import Sequence

import pandas as pd

from drawiq.temporal import build_draw_slots
from drawiq.validation import DIGIT_COLUMNS

DEFAULT_LAGS = (1, 2, 3, 5, 7, 14, 30)
DEFAULT_WINDOWS = (10, 30, 60, 100)


def _validate_intervals(
    intervals: Sequence[int],
    name: str,
) -> tuple[int, ...]:
    """Validate positive and unique interval values."""
    values = tuple(intervals)

    if not values:
        raise ValueError(f"{name} must not be empty.")

    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must contain positive integers.")

    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates.")

    return values


def build_calendar_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct calendar and draw-session features."""
    draws = build_draw_slots(df)
    dates = draws["draw_date"]

    return pd.DataFrame(
        {
            "draw_slot": draws["draw_slot"],
            "day_of_week": dates.dt.day_of_week,
            "day_of_month": dates.dt.day,
            "month": dates.dt.month,
            "is_weekend": dates.dt.day_of_week.ge(5).astype(int),
            "is_evening": (draws["draw_session"].eq("evening").astype(int)),
        }
    )


def build_lag_features(
    df: pd.DataFrame,
    lags: Sequence[int] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Construct historical digits at exact draw-slot lags."""
    lags = _validate_intervals(lags, "Lags")
    draws = build_draw_slots(df)

    slots = draws["draw_slot"]
    history = draws.set_index("draw_slot")[DIGIT_COLUMNS]

    features = {
        "draw_slot": slots.to_numpy(),
    }

    for lag in lags:
        previous_slots = slots - lag
        available = previous_slots.isin(history.index)

        features[f"lag_{lag}_available"] = available.astype(int).to_numpy()

        for column in DIGIT_COLUMNS:
            features[f"{column}_lag_{lag}"] = previous_slots.map(
                history[column]
            ).to_numpy()

    return pd.DataFrame(features)


def build_rolling_frequency_features(
    df: pd.DataFrame,
    windows: Sequence[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Calculate digit frequencies from previous scheduled slots."""
    windows = _validate_intervals(windows, "Windows")
    draws = build_draw_slots(df)

    slots = draws["draw_slot"].to_numpy()

    full_index = pd.RangeIndex(
        start=0,
        stop=int(slots.max()) + 1,
    )

    history = draws.set_index("draw_slot")[DIGIT_COLUMNS].reindex(full_index)

    observed = history[DIGIT_COLUMNS[0]].notna()

    features = {"draw_slot": slots}

    for window in windows:
        counts = (
            observed.astype(int)
            .shift(1, fill_value=0)
            .rolling(window=window, min_periods=1)
            .sum()
        )

        features[f"rolling_{window}_observations"] = (
            counts.reindex(slots).astype(int).to_numpy()
        )

        denominator = counts.where(counts > 0)

        for column in DIGIT_COLUMNS:
            for digit in range(10):
                matches = history[column].eq(digit)

                frequency = (
                    matches.astype(int)
                    .shift(1, fill_value=0)
                    .rolling(window=window, min_periods=1)
                    .sum()
                    .div(denominator)
                )

                name = f"{column}_freq_{digit}_w{window}"

                features[name] = frequency.reindex(slots).to_numpy()

    return pd.DataFrame(features)


def build_rolling_statistical_features(
    df: pd.DataFrame,
    windows: Sequence[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Calculate historical rolling means and standard deviations."""
    windows = _validate_intervals(windows, "Windows")
    draws = build_draw_slots(df)

    slots = draws["draw_slot"].to_numpy()

    full_index = pd.RangeIndex(
        start=0,
        stop=int(slots.max()) + 1,
    )

    history = draws.set_index("draw_slot")[DIGIT_COLUMNS].reindex(full_index).shift(1)

    features = {"draw_slot": slots}

    for window in windows:
        for column in DIGIT_COLUMNS:
            rolling = history[column].rolling(
                window=window,
                min_periods=1,
            )

            features[f"{column}_mean_w{window}"] = (
                rolling.mean().reindex(slots).to_numpy()
            )

            features[f"{column}_std_w{window}"] = (
                rolling.std(ddof=0).reindex(slots).to_numpy()
            )

    return pd.DataFrame(features)
