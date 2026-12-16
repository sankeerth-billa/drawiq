import pandas as pd
import pytest

from drawiq.ingestion import OUTPUT_COLUMNS, load_maryland_pick3


@pytest.fixture
def sample_workbook(tmp_path):
    """Create a small Excel workbook for ingestion tests."""
    path = tmp_path / "sample.xlsx"

    data = pd.DataFrame(
        {
            "Date": ["2026-01-02", "2026-01-01", "2026-01-01"],
            "Draw": ["Evening", "Evening", "Midday"],
            "Winning number": [928, 61, 7],
            "Digit 1": [9, 0, 0],
            "Digit 2": [2, 6, 0],
            "Digit 3": [8, 1, 7],
        }
    )

    data.to_excel(
        path,
        sheet_name="Maryland Pick 3 results",
        index=False,
    )

    return path


def test_output_schema(sample_workbook):
    df = load_maryland_pick3(sample_workbook)

    assert df.columns.tolist() == OUTPUT_COLUMNS
    assert len(df) == 3


def test_leading_zeros(sample_workbook):
    df = load_maryland_pick3(sample_workbook)

    assert df["winning_number"].tolist() == ["007", "061", "928"]


def test_chronological_order(sample_workbook):
    df = load_maryland_pick3(sample_workbook)

    assert df["draw_date"].is_monotonic_increasing
    assert df["draw_session"].tolist() == [
        "midday",
        "evening",
        "evening",
    ]


def test_state_identifier(sample_workbook):
    df = load_maryland_pick3(sample_workbook)

    assert df["state"].eq("MD").all()


def test_date_conversion(sample_workbook):
    df = load_maryland_pick3(sample_workbook)

    assert pd.api.types.is_datetime64_any_dtype(df["draw_date"])


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_maryland_pick3(tmp_path / "missing.xlsx")


def test_missing_columns(tmp_path):
    path = tmp_path / "invalid.xlsx"

    pd.DataFrame({"Date": ["2026-01-01"]}).to_excel(
        path,
        sheet_name="Maryland Pick 3 results",
        index=False,
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        load_maryland_pick3(path)
