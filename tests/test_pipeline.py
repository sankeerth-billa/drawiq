import pandas as pd
import pytest

from drawiq.pipeline import process_maryland_pick3


@pytest.fixture
def source_workbook(tmp_path):
    """Create a small source workbook for pipeline tests."""
    path = tmp_path / "source.xlsx"

    pd.DataFrame(
        {
            "Date": ["2026-01-01", "2026-01-01"],
            "Draw": ["Evening", "Midday"],
            "Winning number": [928, 7],
            "Digit 1": [9, 0],
            "Digit 2": [2, 0],
            "Digit 3": [8, 7],
        }
    ).to_excel(
        path,
        sheet_name="Maryland Pick 3 results",
        index=False,
    )

    return path


def test_pipeline_creates_csv(source_workbook, tmp_path):
    output = tmp_path / "processed.csv"

    df = process_maryland_pick3(source_workbook, output)

    assert output.is_file()
    assert len(df) == 2


def test_pipeline_preserves_leading_zeros(source_workbook, tmp_path):
    output = tmp_path / "processed.csv"

    process_maryland_pick3(source_workbook, output)

    df = pd.read_csv(output, dtype={"winning_number": str})

    assert df["winning_number"].tolist() == ["007", "928"]


def test_pipeline_creates_output_directory(source_workbook, tmp_path):
    output = tmp_path / "nested" / "processed.csv"

    process_maryland_pick3(source_workbook, output)

    assert output.is_file()


def test_pipeline_protects_source_file(source_workbook):
    original = source_workbook.read_bytes()

    with pytest.raises(ValueError, match="must be different"):
        process_maryland_pick3(source_workbook, source_workbook)

    assert source_workbook.read_bytes() == original


def test_pipeline_missing_input(tmp_path):
    output = tmp_path / "processed.csv"

    with pytest.raises(FileNotFoundError):
        process_maryland_pick3(tmp_path / "missing.xlsx", output)

    assert not output.exists()


def test_pipeline_rejects_invalid_data(source_workbook, tmp_path):
    df = pd.read_excel(source_workbook)
    df.loc[0, "Digit 1"] = 10

    df.to_excel(
        source_workbook,
        sheet_name="Maryland Pick 3 results",
        index=False,
    )

    output = tmp_path / "processed.csv"

    with pytest.raises(ValueError, match="outside 0-9"):
        process_maryland_pick3(source_workbook, output)

    assert not output.exists()


def test_pipeline_csv_roundtrip(source_workbook, tmp_path):
    output = tmp_path / "processed.csv"

    expected = process_maryland_pick3(source_workbook, output)

    actual = pd.read_csv(
        output,
        dtype={"winning_number": str},
        parse_dates=["draw_date"],
    )

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
    )
