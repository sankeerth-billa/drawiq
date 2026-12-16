
# DrawIQ

DrawIQ is a machine learning research project focused on understanding
randomness and evaluating predictability in historical lottery draws.

The project starts with Maryland Pick 3 data to investigate whether
historical outcomes contain meaningful statistical patterns or temporal
dependencies.

## Objectives

- Collect and validate historical lottery draw data.
- Analyze digit distributions and temporal patterns.
- Test statistical randomness and independence.
- Develop and compare machine learning models.
- Evaluate model performance against random baselines.
- Build a reproducible research pipeline.

## Dataset

The initial dataset contains historical Maryland Pick 3 results
from April 14, 2010, through December 13, 2026.

| Property | Value |
| --- | --- |
| Total records | 12,162 |
| Midday draws | 6,080 |
| Evening draws | 6,082 |
| Estimated coverage | 99.8850% |
| Potentially missing draw slots | 14 |

Coverage is estimated under the assumption of two draws per day.
Historical draw schedules and official results have not yet been
independently verified.

See [Data Sources](docs/data_sources.md) for the dataset schema,
source information, quality checks, and known limitations.

## Project Structure

```text
drawiq/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── data_sources.md
├── notebooks/
├── src/
│   └── drawiq/
│       ├── __init__.py
│       ├── ingestion.py
│       ├── validation.py
│       └── pipeline.py
├── tests/
│   ├── test_package.py
│   ├── test_ingestion.py
│   ├── test_validation.py
│   └── test_pipeline.py
├── pyproject.toml
├── LICENSE
└── README.md
```

## Getting Started

Python 3.12 or later is required.

```bash
git clone https://github.com/sankeerth-billa/drawiq.git
cd drawiq

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e ".[dev]"
```

## Data Processing

Obtain the Maryland Pick 3 Excel workbook described in the
[data source documentation](docs/data_sources.md).

Place the workbook at:

```text
data/raw/maryland-pick-3-results.xlsx
```

Run the processing pipeline:

```bash
python -m drawiq.pipeline \
  --input data/raw/maryland-pick-3-results.xlsx \
  --output data/processed/maryland_pick3.csv
```

The pipeline loads, standardizes, validates, and exports the
historical records.

Raw and processed datasets are excluded from version control.

When reading the processed CSV with Pandas, preserve winning
numbers as strings:

```python
import pandas as pd

df = pd.read_csv(
    "data/processed/maryland_pick3.csv",
    dtype={"winning_number": str},
    parse_dates=["draw_date"],
)
```

## Development

Run the tests:

```bash
python -m pytest
```

Check code quality and formatting:

```bash
python -m ruff check .
python -m ruff format --check .
```

Tests use synthetic data and do not require the historical workbook.

## Project Status

- [x] Project foundation
- [x] Historical data ingestion
- [x] Data validation
- [x] Automated processing pipeline
- [x] Historical completeness audit
- [ ] Exploratory data analysis
- [ ] Statistical randomness testing
- [ ] Feature engineering
- [ ] Baseline and machine learning models
- [ ] Chronological model evaluation
- [ ] Historical dataset expansion
- [ ] Interactive dashboard

## Research Limitations

Lottery draws are designed to be random. Historical patterns do not
necessarily indicate future predictability.

Model performance will be evaluated against random baselines using
chronologically separated training and evaluation data.

This project is intended for statistical research and machine learning
experimentation, not gambling recommendations.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE)
for details. The software license does not establish redistribution
rights for third-party datasets.
