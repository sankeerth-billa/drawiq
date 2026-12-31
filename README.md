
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

~~~text
drawiq/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── data_sources.md
│   ├── exploratory_analysis.md
│   ├── statistical_analysis.md
│   ├── experimental_design.md
│   ├── feature_engineering.md
│   └── machine_learning.md
├── notebooks/
│   ├── 01_maryland_pick3_eda.ipynb
│   ├── 02_maryland_pick3_randomness.ipynb
│   ├── 03_maryland_pick3_features.ipynb
│   └── 04_maryland_pick3_machine_learning.ipynb
├── reports/
│   └── figures/ (generated locally)
├── src/
│   └── drawiq/
│       ├── __init__.py
│       ├── ingestion.py
│       ├── validation.py
│       ├── pipeline.py
│       ├── analysis.py
│       ├── visualization.py
│       ├── reporting.py
│       ├── statistical_tests.py
│       ├── temporal.py
│       ├── correction.py
│       ├── statistical_analysis.py
│       ├── statistical_visualization.py
│       ├── features.py
│       ├── targets.py
│       ├── feature_pipeline.py
│       ├── splitting.py
│       ├── metrics.py
│       ├── baselines.py
│       ├── preprocessing.py
│       ├── models.py
│       ├── experiments.py
│       └── model_visualization.py
├── tests/
│   ├── test_package.py
│   ├── test_ingestion.py
│   ├── test_validation.py
│   ├── test_pipeline.py
│   ├── test_analysis.py
│   ├── test_visualization.py
│   ├── test_reporting.py
│   ├── test_correction.py
│   ├── test_statistical_tests.py
│   ├── test_temporal.py
│   ├── test_statistical_analysis.py
│   ├── test_statistical_visualization.py
│   ├── test_features.py
│   ├── test_feature_pipeline.py
│   ├── test_splitting.py
│   ├── test_metrics.py
│   ├── test_baselines.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_experiments.py
│   └── test_model_visualization.py
├── pyproject.toml
├── LICENSE
└── README.md
~~~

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

## Exploratory Data Analysis

The exploratory analysis examines:

- Overall digit frequencies.
- Positional digit distributions.
- Historical outcome frequencies.
- Midday and evening draw distributions.
- Annual dataset coverage.
- Temporal variation in digit frequencies.

### Preliminary findings

- The dataset contains 36,486 individual digit observations.
- All 1,000 possible three-digit outcomes are represented.
- Overall digit proportions remain within approximately
  0.21 percentage points of the uniform expectation.
- Observed differences do not establish statistical
  significance or future predictability.

See [Exploratory Analysis](docs/exploratory_analysis.md)
for the complete descriptive findings and limitations.

### Generate research figures

After processing the historical dataset, run:

~~~bash
MPLBACKEND=Agg python -m drawiq.reporting --input data/processed/maryland_pick3.csv --output-dir reports/figures
~~~

The reporting pipeline generates six research figures.
Generated figures are excluded from version control.

### Research notebook

Install the optional research dependencies:

~~~bash
python -m pip install -e ".[dev,research]"
~~~

Register the project kernel:

~~~bash
python -m ipykernel install --user --name drawiq --display-name "Python (DrawIQ)"
~~~

Launch JupyterLab:

~~~bash
python -m jupyterlab
~~~

Open [Maryland Pick 3 EDA](notebooks/01_maryland_pick3_eda.ipynb)
and select the DrawIQ kernel.

The notebook reuses the analytical and reporting modules
to reproduce the descriptive research findings.

Notebook outputs are excluded from the published notebook.

## Statistical Randomness Analysis

The statistical research pipeline evaluates five categories
of hypothesis tests:

| Method | Experiments |
|---|---:|
| Uniformity testing | 5 |
| Positional independence | 3 |
| Session independence | 3 |
| Temporal autocorrelation | 15 |
| Runs testing | 3 |
| Total | 29 |

Temporal analysis preserves scheduled draw intervals and
accounts for missing observations.

Holm-Bonferroni correction is applied across all 29 tests
to control the family-wise error rate.

### Statistical findings

| Metric | Result |
|---|---:|
| Historical observations | 12,162 |
| Hypothesis tests | 29 |
| Raw significant results | 2 |
| Adjusted significant results | 0 |
| Minimum raw p-value | 0.020 |
| Minimum adjusted p-value | 0.580 |
| Maximum absolute autocorrelation | 0.020594 |

At the 5% significance level, none of the experiments
remained significant after multiple-testing correction.

These results do not establish complete randomness or
demonstrate future predictability.

See [Statistical Analysis](docs/statistical_analysis.md)
for the complete methodology, results, and limitations.

### Statistical research notebook

Open [Maryland Pick 3 Randomness Analysis](notebooks/02_maryland_pick3_randomness.ipynb)
using the DrawIQ Jupyter kernel.

The notebook executes the statistical pipeline and generates
four research figures covering p-values, autocorrelation,
runs statistics, and significance decisions.

To execute the notebook from the repository root:

~~~bash
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python -m jupyter nbconvert --to notebook --execute --output-dir reports/figures --ExecutePreprocessor.timeout=120 notebooks/02_maryland_pick3_randomness.ipynb
~~~

The historical dataset must be processed before execution.
Generated outputs remain excluded from version control.

## Feature Engineering

The feature pipeline constructs historical and calendar
features for supervised learning experiments.

| Feature group | Count |
|---|---:|
| Calendar and session | 5 |
| Historical digit lags | 21 |
| Lag availability | 7 |
| Rolling digit frequencies | 120 |
| Rolling observation counts | 4 |
| Rolling means | 12 |
| Rolling standard deviations | 12 |
| Total | 181 |

Historical features use scheduled draw slots and exclude
current and future outcomes.

Missing historical observations are preserved rather than
replaced with fabricated values.

### Build a supervised dataset

~~~python
from drawiq.analysis import load_processed_draws
from drawiq.feature_pipeline import build_supervised_dataset

df = load_processed_draws("data/processed/maryland_pick3.csv")

X, y = build_supervised_dataset(df)
~~~

The feature matrix contains 12,162 observations and
181 candidate features. The target matrix contains three
individual digit labels and the complete outcome.

Draw-slot identifiers are retained as indexes and excluded
from model inputs.

### Experimental design

| Partition | Observations |
|---|---:|
| Training | 8,513 |
| Validation | 1,824 |
| Retrospective testing | 1,825 |

Partitions are chronological and are not shuffled.

The primary evaluation metric is per-digit log loss.
Models will be compared against uniform and
historical-frequency baselines.

The historical dataset has already been explored.
A separate prospective evaluation is required for
stronger evidence of generalization.

See [Experimental Design](docs/experimental_design.md)
and [Feature Engineering](docs/feature_engineering.md)
for the methodology and limitations.

### Feature engineering notebook

Open [Maryland Pick 3 Features](notebooks/03_maryland_pick3_features.ipynb)
using the DrawIQ Jupyter kernel.

The notebook reproduces feature construction, dataset
quality assessment, chronological partitioning and
leakage verification.

Candidate features have not yet demonstrated predictive
value.

## Machine Learning Analysis

DrawIQ compares five probabilistic model families using
chronologically separated training and validation observations.

| Model | Validation log loss |
| --- | ---: |
| Uniform baseline | 2.302585 |
| Historical frequency | 2.303055 |
| Random forest | 2.303177 |
| XGBoost | 2.303743 |
| Logistic regression | 2.303930 |

None of the tested alternative models improved validation
log loss relative to uniform probabilities.

The experiment includes 181 engineered features, 438 transformed
features and eleven supervised model configurations.

### Reproduce the model comparison

~~~python
from drawiq.analysis import load_processed_draws
from drawiq.experiments import run_validation_experiment

df = load_processed_draws("data/processed/maryland_pick3.csv")

summary = run_validation_experiment(df)

print(summary.to_string(index=False))
~~~

See [Machine Learning Analysis](docs/machine_learning.md)
for the methodology, experimental results and limitations.

The [machine learning notebook](notebooks/04_maryland_pick3_machine_learning.ipynb)
reproduces the supervised learning experiments and visualizations.

The retrospective test partition remains reserved for the
next evaluation phase.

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
- [x] Exploratory data analysis
- [x] Statistical randomness testing
- [x] Feature engineering
- [x] Baseline and machine learning models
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
