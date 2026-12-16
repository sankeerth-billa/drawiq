import pandas as pd
import pytest

from drawiq.validation import validate_draws


@pytest.fixture
def valid_draws():
    """Create valid synthetic Pick 3 records."""
    return pd.DataFrame(
        {
            "state": ["MD", "MD"],
            "draw_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "draw_session": ["midday", "evening"],
            "winning_number": ["007", "928"],
            "digit_1": [0, 9],
            "digit_2": [0, 2],
            "digit_3": [7, 8],
        }
    )


def test_valid_draws(valid_draws):
    assert validate_draws(valid_draws) is None


def test_empty_dataset(valid_draws):
    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_draws(valid_draws.iloc[0:0])


def test_missing_columns(valid_draws):
    df = valid_draws.drop(columns=["digit_1"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_draws(df)


def test_missing_values(valid_draws):
    valid_draws.loc[0, "winning_number"] = None

    with pytest.raises(ValueError, match="missing values"):
        validate_draws(valid_draws)


def test_invalid_state(valid_draws):
    valid_draws.loc[0, "state"] = "Maryland"

    with pytest.raises(ValueError, match="Invalid state"):
        validate_draws(valid_draws)


def test_invalid_date_type(valid_draws):
    valid_draws["draw_date"] = valid_draws["draw_date"].astype(str)

    with pytest.raises(ValueError, match="datetime"):
        validate_draws(valid_draws)


def test_invalid_session(valid_draws):
    valid_draws.loc[0, "draw_session"] = "morning"

    with pytest.raises(ValueError, match="Invalid draw session"):
        validate_draws(valid_draws)


def test_numeric_winning_number(valid_draws):
    valid_draws["winning_number"] = [7, 928]

    with pytest.raises(ValueError, match="must be strings"):
        validate_draws(valid_draws)


@pytest.mark.parametrize("number", ["7", "1234", "ABC", "-12"])
def test_invalid_winning_number(valid_draws, number):
    valid_draws.loc[0, "winning_number"] = number

    with pytest.raises(ValueError, match="exactly three digits"):
        validate_draws(valid_draws)


def test_non_integer_digit(valid_draws):
    valid_draws["digit_1"] = [0.5, 9.0]

    with pytest.raises(ValueError, match="must contain integers"):
        validate_draws(valid_draws)


@pytest.mark.parametrize("digit", [-1, 10])
def test_digit_out_of_range(valid_draws, digit):
    valid_draws.loc[0, "digit_1"] = digit

    with pytest.raises(ValueError, match="outside 0-9"):
        validate_draws(valid_draws)


def test_inconsistent_digits(valid_draws):
    valid_draws.loc[0, "digit_3"] = 8

    with pytest.raises(ValueError, match="do not match"):
        validate_draws(valid_draws)


def test_duplicate_draws(valid_draws):
    df = pd.concat([valid_draws, valid_draws], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate draws"):
        validate_draws(df)


def test_repeated_winning_numbers_allowed(valid_draws):
    valid_draws["winning_number"] = ["007", "007"]
    valid_draws["digit_1"] = [0, 0]
    valid_draws["digit_2"] = [0, 0]
    valid_draws["digit_3"] = [7, 7]

    assert validate_draws(valid_draws) is None
