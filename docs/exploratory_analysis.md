# Exploratory Data Analysis

## Research objective

This analysis examines historical Maryland Pick 3 draws
for observable deviations from a uniform random process.

The objective is descriptive rather than predictive.

## Dataset overview

| Metric | Value |
| --- | ---: |
| Start date | 2010-04-14 |
| End date | 2026-12-13 |
| Total draws | 12,162 |
| Midday draws | 6,080 |
| Evening draws | 6,082 |
| Individual digits | 36,486 |
| Unique outcomes | 1,000 |
| Leading-zero outcomes | 1,143 |
| Missing values | 0 |
| Duplicate draw identifiers | 0 |
| Provisional missing draw slots | 14 |
| Estimated calendar coverage | 99.8850% |

Calendar coverage assumes two draws per day.
Missing slots require independent verification.

See [Data Sources](data_sources.md) for details.

## Overall digit distribution

| Digit | Observed count | Observed frequency |
| ---: | ---: | ---: |
| 0 | 3,589 | 9.8366% |
| 1 | 3,621 | 9.9244% |
| 2 | 3,648 | 9.9984% |
| 3 | 3,620 | 9.9216% |
| 4 | 3,640 | 9.9764% |
| 5 | 3,651 | 10.0066% |
| 6 | 3,692 | 10.1189% |
| 7 | 3,723 | 10.2039% |
| 8 | 3,638 | 9.9709% |
| 9 | 3,664 | 10.0422% |

The expected count for each digit is 3,648.6.

Observed proportions remain within approximately
0.21 percentage points of the uniform expectation.

## Positional digit distribution

| Position | Observed mean | Theoretical mean |
| --- | ---: | ---: |
| First | 4.5575 | 4.5 |
| Second | 4.4988 | 4.5 |
| Third | 4.5011 | 4.5 |

The positional means are close to theoretical expectations.
Formal tests are required to evaluate the distributions.

## Winning number frequency

| Statistic | Value |
| --- | ---: |
| Possible outcomes | 1,000 |
| Mean occurrence count | 12.162 |
| Standard deviation | 3.407 |
| Minimum occurrence count | 4 |
| First quartile | 10 |
| Median | 12 |
| Third quartile | 14 |
| Maximum occurrence count | 24 |

Historical occurrence counts do not establish future
predictive performance.

## Draw session comparison

Midday and evening distributions were compared using
normalized digit proportions.

The largest observed session difference was approximately
0.502 percentage points.

Formal testing is required to assess this difference.

## Temporal analysis

Annual draw counts and digit proportions were examined
across 17 calendar years.

The first and final calendar years have partial coverage.

Observed fluctuations do not establish temporal dependence
or distribution drift.

## Reproducibility

Generate research figures using the drawiq.reporting module.

The research notebook is available at
notebooks/01_maryland_pick3_eda.ipynb.

Both reuse the existing analytical and visualization modules.

## Limitations

- Historical records require independent verification.
- Missing draw slots remain unverified.
- Descriptive analysis does not establish significance.
- Marginal uniformity does not establish independence.
- Predictive models have not yet been evaluated.
- Source data redistribution permissions remain unverified.

## Next steps

- Chi-square goodness-of-fit testing.
- Positional and session independence testing.
- Temporal autocorrelation analysis.
- Multiple-testing correction.
- Chronological evaluation against random baselines.
