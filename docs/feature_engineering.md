# Feature Engineering

## Objective

Construct historical and calendar features for supervised
learning experiments on Maryland Pick 3 observations.

Feature construction must not access current or future
draw outcomes.

## Dataset

- Historical observations: 12,162
- Candidate model features: 181
- Target columns: 4
- Feature matrix memory usage: 16.75 MiB

## Feature Groups

| Group | Features |
| --- | ---: |
| Calendar and session | 5 |
| Historical digit lags | 21 |
| Lag availability | 7 |
| Rolling digit frequencies | 120 |
| Rolling observation counts | 4 |
| Rolling means | 12 |
| Rolling standard deviations | 12 |
| Total | 181 |

## Historical Lags

Scheduled draw-slot lags:

1, 2, 3, 5, 7, 14, 30.

Missing historical slots remain unavailable rather than
being replaced with fabricated outcomes.

## Rolling Windows

Scheduled window lengths:

10, 30, 60, 100.

Digit frequencies are normalized using the number of
available historical observations.

Rolling statistics include means and population standard
deviations.

All rolling calculations exclude the current observation.

## Target Construction

Three individual digit targets are retained alongside
the complete three-digit outcome.

Leading zeros are preserved.

Draw-slot identifiers are retained as indexes and are
excluded from model inputs.

## Dataset Quality

- Total feature values: 2,201,322
- Missing feature values: 591
- Rows containing missing features: 100
- Complete feature rows: 12,062
- Missing target values: 0

Missing feature values are preserved until model-specific
preprocessing.

## Leakage Prevention

The following checks passed:

- Current outcome leakage
- Future outcome leakage
- Historical prefix invariance
- Historical target preservation
- Feature and target separation
- Chronological alignment
- Missing draw handling

These checks support the causal construction of historical
features but do not replace chronological model evaluation.

## Experimental Partitions

| Partition | Observations |
| --- | ---: |
| Training | 8,513 |
| Validation | 1,824 |
| Retrospective testing | 1,825 |

See experimental_design.md for the evaluation protocol.

## Limitations

The candidate features have not demonstrated predictive
value.

Rolling means and standard deviations contain information
already represented by positional digit frequencies.

Feature groups should be evaluated separately to assess
their incremental contribution.

Historical source accuracy and draw scheduling assumptions
require independent verification.

Separate digit classifiers do not directly represent joint
dependencies among digit positions.

## Software Verification

Phase 5 added 32 automated tests covering feature
construction, target alignment and leakage prevention.

The complete project contains 205 passing automated tests
at the time of verification.
