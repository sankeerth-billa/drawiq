# Machine Learning Analysis

## Research Objective

This experiment investigates whether historical Maryland Pick 3
features improve probabilistic predictions relative to uniform
and historical-frequency baselines.

## Dataset

| Property | Value |
| --- | ---: |
| Historical observations | 12,162 |
| Training observations | 8,513 |
| Validation observations | 1,824 |
| Retrospective test observations | 1,825 |
| Engineered features | 181 |
| Transformed features | 438 |
| Digit positions | 3 |
| Classes per position | 10 |

The dataset is partitioned chronologically without random shuffling.

The retrospective test partition is reserved for subsequent
model evaluation.

## Preprocessing

Calendar categories and historical digit lags are one-hot
encoded. Missing lag observations have a dedicated category.

Rolling numerical features are median-imputed and standardized.
Binary availability and calendar indicators are preserved.

All learned preprocessing parameters are fitted exclusively
on training observations.

## Model Configurations

Five model families were evaluated.

| Model | Selected configuration |
| --- | --- |
| Uniform | Equal probability of 0.1 per digit |
| Historical frequency | Position-specific Laplace smoothing, alpha = 1 |
| Logistic regression | C = 0.0001, equivalent alpha = 10000 |
| Random forest | 200 trees, depth 3, minimum leaf size 50 |
| XGBoost | 100 rounds, depth 1, learning rate 0.03 |

Each supervised model trains three separate classifiers,
one for each digit position.

## Hyperparameter Experiments

Eleven supervised model configurations were evaluated.

- Logistic regression: five regularization strengths.
- Random forest: maximum depths of 3, 6 and 12.
- XGBoost: maximum depths of 1, 2 and 3.

Configurations were selected using validation log loss.

## Evaluation Metrics

Multiclass log loss is the primary evaluation metric.

Secondary metrics include multiclass Brier score,
individual digit accuracy, exact outcome accuracy
and training-to-validation generalization gap.

Under independent uniform digit probabilities:

- Log loss is ln(10), approximately 2.302585.
- Multiclass Brier score is 0.9.
- Expected individual digit accuracy is 10%.
- Expected exact outcome accuracy is 0.1%.

Deterministic argmax decisions resolve probability ties
using the lowest class label.

## Validation Results

| Model | Log loss | Brier score | Digit accuracy | Exact accuracy |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 2.302585 | 0.900000 | 9.9963% | 0.0548% |
| Historical frequency | 2.303055 | 0.900094 | 10.1791% | 0.1645% |
| Random forest | 2.303177 | 0.900119 | 9.6491% | 0.1645% |
| XGBoost | 2.303743 | 0.900234 | 9.7953% | 0.0548% |
| Logistic regression | 2.303930 | 0.900272 | 10.2887% | 0.0548% |

The uniform baseline achieved the lowest validation log loss.

The alternative models did not demonstrate improved
probability estimation according to the primary metric.

## Generalization Analysis

| Model | Training log loss | Validation log loss | Gap |
| --- | ---: | ---: | ---: |
| Uniform | 2.302585 | 2.302585 | 0.000000 |
| Historical frequency | 2.302194 | 2.303055 | 0.000861 |
| Random forest | 2.287680 | 2.303177 | 0.015497 |
| XGBoost | 2.290695 | 2.303743 | 0.013048 |
| Logistic regression | 2.290582 | 2.303930 | 0.013348 |

Stronger logistic regression regularization substantially
reduced the generalization gap.

Increasing tree depth improved training performance but
worsened validation performance for random forest and XGBoost.

These findings are consistent with overfitting to historical
variation, although sampling variation and distribution
changes may also contribute.

## Research Visualizations

The reporting module generates four figures:

- Validation log loss comparison.
- Validation Brier score comparison.
- Training-to-validation generalization gap.
- Individual digit and exact outcome accuracy.

Generated figures are retained locally.

## Reproducibility

Run the experiment from the repository root.

~~~python
from drawiq.analysis import load_processed_draws
from drawiq.experiments import run_validation_experiment
from drawiq.model_visualization import generate_model_figures

df = load_processed_draws("data/processed/maryland_pick3.csv")

summary = run_validation_experiment(df)

print(summary.to_string(index=False))

generate_model_figures(summary, "reports/figures")
~~~

The complete research workflow is also available in
[the machine learning notebook](../notebooks/04_maryland_pick3_machine_learning.ipynb).

## Software Verification

This phase includes automated tests for:

- Chronological dataset splitting.
- Probability evaluation metrics.
- Statistical probability baselines.
- Training-only preprocessing.
- Supervised model implementations.
- Model comparison reproducibility.
- Reserved test partition isolation.
- Research figure generation.

The full project test suite contains 389 passing tests
at the time of verification.

## Research Limitations

- Historical source accuracy requires independent verification.
- Draw scheduling assumptions remain unverified.
- The evaluated hyperparameter search space is limited.
- Separate digit classifiers do not directly model joint dependencies.
- Validation outcomes were used for model selection.
- Statistical uncertainty has not yet been quantified.
- Earlier exploratory analysis examined all historical observations.
- XGBoost currently requires all ten classes in each training target.
- Historical observations do not establish future predictability.

## Conclusion

Within the investigated dataset and model configurations,
none of the alternative models achieved lower validation
log loss than uniform probabilities.

The next research phase will evaluate retrospective
generalization, probability calibration and statistical
uncertainty.

Negative predictive results remain valid research findings.
