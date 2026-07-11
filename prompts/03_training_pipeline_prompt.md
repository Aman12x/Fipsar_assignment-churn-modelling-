# Prompt 3: Training Pipeline Design

Design and implement an end-to-end training pipeline for a binary churn classifier (roughly 16 percent positive rate), notebook style, one cell at a time, with industry best practices throughout. The plan is logistic regression, then decision tree, then XGBoost, then a rigorous comparison. Discuss the design with me before writing code.

## Non-negotiable validation rules

- Stratified 80/20 train/test split with a fixed seed. The test set is scored exactly once, after all model selection is complete
- One shared StratifiedKFold(5) splitter reused for every model so comparisons are paired on identical folds
- All tuning, threshold selection, and model choice happens on the training pool via cross-validation

## Leakage controls

- Every stateful transform (scalers, encoders, any group-statistic feature) lives inside a scikit-learn Pipeline and is fit within CV folds only
- Any feature computed from group statistics (for example, salary relative to department and age-band peers) must be a custom transformer: learn the lookup table on fit from training rows, apply the stored table on transform, with a global fallback for unseen groups. Include a smoke test that fits on train and transforms test, checking for NaNs
- Operating thresholds are derived from out-of-fold probabilities on the training pool, never from the test set

## Model specifications

1. **Naive logistic regression.** Raw features, standardized, regularization strength tuned by grid search. This is the floor
2. **Engineered logistic regression.** Give the linear model what the EDA proved it cannot see on its own: nonlinear encodings for non-monotonic ordinals (categorical encoding of satisfaction), explicit interaction product terms, and the peer-residual feature. Tune it the same way. The gap between naive and engineered LR measures what feature engineering buys
3. **Decision tree.** No scaling, no hand-built interactions. Constrain hard via grid search over max_depth, min_samples_leaf, min_samples_split. Its role is to test whether nonlinearity alone, without ensembling, closes the gap
4. **XGBoost.** Same feature front-end as the tree. scale_pos_weight set to the negative-to-positive ratio. Randomized search over n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, and reg_lambda. Follow with an Optuna TPE study (around 100 trials, wider space including reg_alpha and gamma) as a convergence sanity check with a best-value-so-far plot

## Imbalance policy

Cost-based weighting only (class_weight balanced, scale_pos_weight). No SMOTE or resampling. Apply the same philosophy to every model so the comparison is clean.

## Evaluation and comparison

- Threshold-free metrics first: AUC-ROC and AUC-PR for every model, CV out-of-fold and single-touch test
- Per-model F1-optimal thresholds selected on out-of-fold probabilities, then precision, recall, F1, and the confusion matrix on the test set at those locked thresholds
- Explicitly demonstrate why accuracy is disqualified at this imbalance (compare against the predict-nobody-churns baseline)
- Overlaid ROC and PR curves for all models on one figure
- SHAP analysis for the winner, checked against the EDA as a leakage sanity gate: if the importance ranking contradicts the segmentation findings, stop and investigate
- Calibration curve and Brier score for the winner, with an honest statement about whether the probabilities are usable as literal risk estimates or only for ranking

## Interpretation expectations

- After each result, interpret it: what the hyperparameter choices imply about signal complexity, whether models converging means the signal is exhausted, and when further tuning would only fit noise
- If model families converge and tuning selects maximal regularization, say so and stop optimizing rather than escalating compute
- Close with a model recommendation weighing performance against complexity and interpretability, and a list of what a production deployment would still need
