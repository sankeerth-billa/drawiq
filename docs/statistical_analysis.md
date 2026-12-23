# Statistical Randomness Analysis

## Objective

This phase examines whether historical Maryland Pick 3 draws
exhibit detectable departures from uniformity, independence,
or random temporal ordering.

The analysis evaluates statistical evidence rather than
assuming that historical lottery outcomes are predictable.

## Dataset

| Attribute | Value |
|---|---|
| State | Maryland |
| Game | Pick 3 |
| Start date | 2010-04-14 |
| End date | 2026-12-13 |
| Observed draws | 12,162 |
| Expected scheduled draws | 12,176 |
| Missing scheduled observations | 14 |
| Unique winning numbers | 1,000 |
| Individual digit observations | 36,486 |

Expected draw counts assume two scheduled draws per day.
Missing observations are not imputed.

See [Data Sources](data_sources.md) for dataset provenance,
validation rules, and completeness limitations.

## Experimental Configuration

| Parameter | Value |
|---|---|
| Significance level | 0.05 |
| Scheduled draw-slot lags | 1, 2, 7, 14, 30 |
| Permutations per autocorrelation test | 999 |
| Random seed | 42 |
| Multiple-testing correction | Holm-Bonferroni |
| Total hypothesis tests | 29 |

A result is classified as significant when its p-value is
strictly below the configured significance level.

## Statistical Methods

### Uniformity

Pearson chi-square goodness-of-fit tests compare observed
frequencies against uniform expected frequencies.

Five experiments examine pooled digits, individual digit
positions, and complete three-digit winning numbers.

Expected frequencies must be at least five per category.

Cohen's w is reported as an effect-size measure.

### Positional Independence

Chi-square contingency tests evaluate associations between
each pair of digit positions.

Cramer's V measures the strength of categorical association.

Pairwise independence does not establish joint independence.

### Session Independence

Chi-square contingency tests examine whether individual
digit distributions differ between midday and evening draws.

Three experiments are conducted, one per digit position.

### Temporal Autocorrelation

Pearson correlation measures linear association between
digits separated by exact scheduled draw-slot intervals.

Missing endpoints are excluded rather than replaced.
Intermediate missing slots are permitted when both endpoints
exist at the specified lag.

Two-sided permutation tests estimate significance by
shuffling digit observations across observed draw slots.

The permutation procedure assumes exchangeability under
the null hypothesis.

Observed constant sequences are rejected because Pearson
correlation is undefined. Degenerate shuffled sequences
receive a zero-valued test statistic by convention.

### Runs Testing

Digits are classified into two groups:

- Low digits: 0 through 4.
- High digits: 5 through 9.

Runs are counted within contiguous scheduled draw segments.
Missing observations separate segments.

Expected runs and variances are calculated conditionally
on the observed group counts within each segment.

A normal approximation provides two-sided p-values.

### Multiple-Testing Correction

Holm-Bonferroni correction is applied across all 29
hypothesis tests to control the family-wise error rate,
assuming valid individual p-values.

## Results

### Uniformity Tests

| Experiment | Chi-square | Raw p-value |
|---|---:|---:|
| Overall digit uniformity | 3.557639 | 0.938048 |
| First digit uniformity | 10.501233 | 0.311450 |
| Second digit uniformity | 6.651538 | 0.673348 |
| Third digit uniformity | 2.476237 | 0.981516 |
| Winning-number uniformity | 953.441539 | 0.846177 |

None of the uniformity tests rejected their null hypotheses
at the unadjusted significance level.

### Positional Independence

| Experiment | Raw p-value | Cramer's V |
|---|---:|---:|
| First vs. second digit | 0.598426 | 0.026560 |
| First vs. third digit | 0.539898 | 0.026877 |
| Second vs. third digit | 0.991049 | 0.022202 |

No statistically significant pairwise associations
were detected.

### Session Independence

| Experiment | Raw p-value | Cramer's V |
|---|---:|---:|
| Session vs. first digit | 0.076625 | 0.035770 |
| Session vs. second digit | 0.804670 | 0.020934 |
| Session vs. third digit | 0.495479 | 0.026263 |

No session-related associations reached the unadjusted
significance threshold.

### Temporal Autocorrelation

| Digit position | Lag 1 | Lag 2 | Lag 7 | Lag 14 | Lag 30 |
|---|---:|---:|---:|---:|---:|
| First | -0.000365 | 0.000216 | -0.004086 | 0.008294 | 0.020594 |
| Second | -0.000571 | -0.003579 | 0.008296 | -0.007494 | -0.004376 |
| Third | 0.017997 | -0.005817 | 0.001983 | -0.004434 | -0.004394 |

The largest absolute correlation was 0.020594.

Two experiments reached the unadjusted significance level:

| Experiment | Correlation | Raw p-value | Adjusted p-value |
|---|---:|---:|---:|
| First digit, lag 30 | 0.020594 | 0.020 | 0.580 |
| Third digit, lag 1 | 0.017997 | 0.043 | 1.000 |

Neither remained significant after multiple-testing correction.

### Runs Testing

| Position | Observed runs | Expected runs | Raw p-value |
|---|---:|---:|---:|
| First digit | 6,101 | 6,082.804 | 0.741070 |
| Second digit | 6,128 | 6,088.083 | 0.468902 |
| Third digit | 6,082 | 6,087.789 | 0.916339 |

Eight contiguous segments were identified.

None of the runs tests detected statistically significant
departures from the tested random-ordering model.

## Overall Findings

| Test category | Tests | Raw significant | Adjusted significant |
|---|---:|---:|---:|
| Uniformity | 5 | 0 | 0 |
| Positional independence | 3 | 0 | 0 |
| Session independence | 3 | 0 | 0 |
| Autocorrelation | 15 | 2 | 0 |
| Runs testing | 3 | 0 | 0 |
| Total | 29 | 2 | 0 |

The minimum raw p-value was 0.020.

The minimum Holm-adjusted p-value was 0.580.

The selected experiments did not identify statistically
significant departures from their null hypotheses after
multiple-testing correction.

These findings do not establish complete randomness or
demonstrate predictive utility.

## Reproducibility

The research notebook is available at:

[02_maryland_pick3_randomness.ipynb](../notebooks/02_maryland_pick3_randomness.ipynb)

Install the development and research dependencies:

    python -m pip install -e ".[dev,research]"

Register the notebook kernel:

    python -m ipykernel install --user --name drawiq \
        --display-name "Python (DrawIQ)"

Prepare the historical dataset using the documented
data ingestion pipeline before executing the notebook.

Execute the notebook:

    OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
    python -m jupyter nbconvert --to notebook --execute \
        --output-dir reports/figures \
        --ExecutePreprocessor.timeout=120 \
        notebooks/02_maryland_pick3_randomness.ipynb

The notebook generates four statistical research figures:

- statistical_p_values.png
- autocorrelation_heatmap.png
- runs_test_statistics.png
- significance_summary.png

Generated figures and historical datasets are excluded
from version control.

## Software Verification

At the completion of statistical implementation:

- 16 multiple-testing correction tests passed.
- 14 statistical unit tests passed.
- 32 temporal unit tests passed.
- 25 statistical integration tests passed.
- 16 statistical visualization tests passed.

The complete project test suite contained 173 passing tests.

## Limitations

- Failure to reject a null hypothesis does not prove it true.
- The tests examine selected forms of statistical dependence.
- Pearson correlation may miss nonlinear relationships.
- Pooled digit uniformity assumes independent observations.
- Permutation testing assumes exchangeability.
- Permutation p-values have finite Monte Carlo resolution.
- Runs testing uses a normal approximation.
- The dataset contains missing scheduled observations.
- Historical records and scheduling assumptions require
  independent verification against official sources.
- Statistical significance does not establish predictive utility.
- These experiments are exploratory rather than a preregistered
  confirmatory study.

## Next Phase

The next phase develops time-aware features for machine
learning experiments.

Chronological evaluation, leakage prevention, and appropriate
random and historical-frequency baselines will be used to
assess out-of-sample predictive performance.
