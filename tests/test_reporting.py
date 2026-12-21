"""Tests for the exploratory reporting pipeline."""

import pandas as pd
import pytest

from drawiq.reporting import generate_figures

EXPECTED_FILES = {
    "overall_digit_frequency.png",
    "positional_digit_frequency.png",
    "winning_number_frequency.png",
    "session_digit_frequency.png",
    "yearly_draw_counts.png",
    "yearly_digit_frequency.png",
}


@pytest.fixture
def processed_file(tmp_path):
    """Create a valid processed dataset for reporting tests."""
    df = pd.DataFrame(
        {
            "state": ["MD", "MD"],
            "draw_date": ["2026-01-01", "2026-01-01"],
            "draw_session": ["midday", "evening"],
            "winning_number": ["007", "123"],
            "digit_1": [0, 1],
            "digit_2": [0, 2],
            "digit_3": [7, 3],
        }
    )

    path = tmp_path / "draws.csv"
    df.to_csv(path, index=False)

    return path


def test_generate_all_figures(processed_file, tmp_path):
    output = tmp_path / "figures"

    generated = generate_figures(processed_file, output)

    assert len(generated) == 6
    assert {path.name for path in generated} == EXPECTED_FILES
    assert all(path.is_file() for path in generated)
    assert all(path.stat().st_size > 0 for path in generated)


def test_create_output_directory(processed_file, tmp_path):
    output = tmp_path / "reports" / "figures"

    assert not output.exists()

    generate_figures(processed_file, output)

    assert output.is_dir()


def test_missing_input_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_figures(
            tmp_path / "missing.csv",
            tmp_path / "figures",
        )


def test_invalid_input_file(processed_file, tmp_path):
    df = pd.read_csv(processed_file)
    df.loc[0, "digit_1"] = 9
    df.to_csv(processed_file, index=False)

    output = tmp_path / "figures"

    with pytest.raises(ValueError):
        generate_figures(processed_file, output)

    assert not output.exists()
