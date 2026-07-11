# Employee Churn Prediction: End-to-End ML Workflow

An end-to-end churn modeling project built on synthetic data with a known data-generating process. The design goal is to demonstrate rigorous, production-grade ML practice at every stage: leak-safe pipelines, honest validation, systematic model comparison, and verification that the final models reach the information-theoretic ceiling of the data.

## Overview

Most modeling projects report a metric with no way to know how good that metric could have been. Because this dataset is synthetic and the generating process is owned, the Bayes-optimal performance is measurable. The headline result is not the AUC itself but the fact that the trained models are statistically indistinguishable from a perfect model on these features.

| Model | Test AUC-ROC | Test AUC-PR | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Naive Logistic Regression | 0.888 | 0.715 | 0.673 | 0.608 | 0.639 |
| Engineered Logistic Regression | 0.892 | 0.720 | 0.676 | 0.643 | 0.659 |
| Decision Tree | 0.881 | 0.674 | 0.590 | 0.691 | 0.636 |
| XGBoost | 0.895 | 0.719 | 0.664 | 0.599 | 0.630 |
| Bayes-optimal oracle | 0.893 | 0.727 | | | |

Precision, recall, and F1 are reported at each model's F1-optimal threshold, selected on out-of-fold training probabilities. The oracle row is the noise-free true probability from the generating process, scored on the same held-out test set.

## Data

10,000 synthetic employees with 8 observable features (department, age, tenure, salary, job satisfaction, weekly hours, recent promotion, remote status) and a binary churn label at a 15.7 percent positive rate.

The target is generated from a nonlinear latent risk process:

- A quadratic low-satisfaction term, producing a sharp churn spike at the bottom of the scale
- Early-tenure risk that decays exponentially with years at company
- Underpayment relative to department and age-band peers, computed as a salary residual rather than raw salary
- Conditional interactions: overwork matters only when satisfaction is low, and a missed promotion matters only at 3 or more years of tenure
- Small department effects (Sales and Support churn more) and a modest remote-work reduction

Gaussian noise is added to the logit, with the noise scale tuned so that the Bayes-optimal AUC-ROC is approximately 0.89. This gives every downstream model a known ceiling to be measured against. Labels are sampled from the resulting probabilities rather than thresholded, so the relationship is genuinely probabilistic. Intermediate quantities (risk score, probability, salary residual) are dropped from the released data to prevent target leakage.

## Method

### Validation design

- Stratified 80/20 train/test split. The test set is scored exactly once, after all model selection is complete.
- A single shared StratifiedKFold(5) splitter is used for every model, so comparisons are paired on identical folds.
- All tuning, threshold selection, and model choice happens on the training pool via cross-validation.

### Leakage controls

- Every stateful transform lives inside a scikit-learn Pipeline and is fit within CV folds only.
- The highest-risk step is a custom PeerSalaryResidual transformer that learns department by age-band salary benchmarks. It stores group means at fit time on training rows and applies the stored table at transform time, with a global-mean fallback for unseen groups. Computing this feature on the full frame is the most common silent leak in this problem class, and the pipeline structure makes it impossible.
- Scalers and encoders follow the same fit-on-train-only discipline.
- Operating thresholds are derived from out-of-fold probabilities on the training pool, never from the test set.

### Models compared

1. **Naive logistic regression.** Raw features, standardized, C tuned by grid search. Establishes the linear floor.
2. **Engineered logistic regression.** Satisfaction encoded as categorical to capture its nonlinear shape, plus explicit interaction terms (overwork under low satisfaction, missed promotion with tenure) and the peer-salary residual. Measures what hand-crafted features buy a linear model.
3. **Decision tree.** Constrained via grid search over depth and leaf-size limits. Tests whether nonlinearity alone, without ensembling, closes the gap.
4. **XGBoost.** Randomized search over 7 hyperparameters with class imbalance handled by scale_pos_weight, verified by a 100-trial Optuna TPE study over a wider 9-parameter space.

### Class imbalance

Handled with cost-based weighting (class_weight balanced for the sklearn models, scale_pos_weight for XGBoost) rather than resampling. SMOTE and similar methods were deliberately avoided because they distort probability calibration and fabricate synthetic rows in data designed to carry realistic noise.

## Findings

### Model complexity bought almost nothing

All four models converge within 0.014 AUC-ROC of each other and within sampling error of the oracle. The engineered logistic regression ties the tuned ensemble. The signal is dominated by a strong monotonic satisfaction effect plus weak interactions, and the residual variance is irreducible noise by construction. This is the environment in which a well-specified linear model matches gradient boosting at a fraction of the complexity.

### Hyperparameter search was run to exhaustion, and it shows

The randomized XGBoost search and the Optuna study converged within 0.002 of each other. The Optuna convergence curve flattens by trial 25, and the best configuration chose depth-2 trees with heavy regularization. When a Bayesian optimizer given a wider space selects a simpler model, the search space is exhausted. This is the practical signature of a performance ceiling, observable even without an oracle.

### Attribution matches the known ground truth

SHAP analysis on the XGBoost model ranks job satisfaction first at roughly 6 times the next feature, consistent with both the EDA and the true process. The engineered peer-salary residual ranks second, ahead of every raw feature including raw salary, confirming that the one feature the model could not construct on its own (it requires group-level statistics) carries real independent signal.

### Ranking quality and probability quality are different competencies

The winning model is excellent at ranking (0.895 AUC-ROC, at the oracle) and poor at probability estimation (Brier score 0.118 against a 0.132 base-rate baseline). Class weighting inflates predicted probabilities, which is why F1-optimal thresholds land near 0.71 rather than 0.5. The scores are rank-reliable but should not be read as literal risk percentages without isotonic or Platt recalibration.

### Accuracy is the wrong metric here, demonstrably

At a 15.7 percent churn rate, predicting that nobody churns scores 84.3 percent accuracy and is useless. Evaluation is centered on AUC-ROC, AUC-PR, and threshold-dependent precision/recall chosen against the imbalance.

## Operating point

At its F1-optimal threshold, the XGBoost model flags 283 of 2,000 test employees. 188 of those flagged actually leave (66.4 percent precision), capturing 188 of 314 total leavers (59.9 percent recall) with 95 false alarms. The threshold policy is a neutral F1 default; in deployment the operating point should be chosen from the precision-recall curve against the actual intervention budget.

## Repository structure

```
.
|- employee_churn.csv          # generated dataset (10,000 rows)
|- churn_modeling.ipynb        # full notebook, data generation through calibration
|- README.md
```

## Reproducibility

All randomness is seeded (numpy, splits, CV, searches, Optuna sampler). Running the notebook top to bottom regenerates the dataset and every reported number.

## Requirements

```
python >= 3.10
numpy, pandas, matplotlib, seaborn
scikit-learn
xgboost
optuna
shap
```

## Limitations

- The data is synthetic. The generating process was designed to be realistic (nonlinear, interactive, noisy, imbalanced) but real churn data carries measurement error, temporal drift, and censoring that this dataset does not.
- The oracle comparison is only possible because the generating process is known. On real data, the equivalent judgment call rests on the indirect signatures demonstrated here: diverse model families converging, tuning selecting maximal regularization, and CV estimates matching test performance.
- Threshold selection uses F1 as a neutral default. A production deployment would tie the threshold to intervention cost and capacity.
