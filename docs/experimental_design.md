# Machine Learning Experimental Design

## Research Question

Can historical Pick 3 features improve probabilistic
predictions over uniform and historical-frequency baselines?

## Hypotheses

- H0: Historical features provide no predictive improvement.
- H1: Historical features provide reproducible predictive
  improvement over the baselines.

## Dataset Partitioning

Historical observations will be partitioned chronologically:

- Training: 70%
- Validation: 15%
- Retrospective testing: 15%

Random shuffling will not be used for partitioning.

## Evaluation Metrics

Primary metric:

- Multiclass log loss

Secondary metrics:

- Multiclass Brier score
- Per-digit accuracy
- Exact-outcome accuracy
- Probability calibration

The uniform per-digit log loss baseline is ln(10),
approximately 2.302585.

## Candidate Models

- Uniform probability baseline
- Historical-frequency baseline
- Logistic regression
- Random forest
- XGBoost

## Leakage Prevention

Features must use only information available before
the corresponding target draw.

Preprocessing parameters must be fitted using training
data only.

Model selection must not use retrospective test results.

Historical-frequency baselines must not access future
observations.

## Prospective Evaluation

The complete historical dataset has already been examined
during exploratory and statistical analysis.

Historical test results will therefore be described as
retrospective evaluation.

A prospective evaluation will use newly collected
observations after the experimental protocol and model
are frozen.

## Research Limitations

- Historical source accuracy requires independent verification.
- Historical draw scheduling assumptions remain unverified.
- Missing observations must not be fabricated.
- Statistical significance does not establish predictability.
- Negative predictive results are valid research findings.
