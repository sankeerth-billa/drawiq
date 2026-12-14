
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

## Project Structure

```text
drawiq/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── src/
│   └── drawiq/
├── tests/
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

## Development

Run the tests:

```bash
python -m pytest
```

Check code quality:

```bash
python -m ruff check .
```

## Project Status

The project is currently under development. The initial focus is on
data collection, validation, and statistical analysis.

## Research Limitations

Lottery draws are designed to be random. Historical patterns do not
necessarily indicate future predictability. This project is intended
for statistical research and machine learning experimentation, not
gambling recommendations.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE)
for details.
