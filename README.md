# Employee Churn Prediction

A churn prediction model that identifies which employees are at risk of leaving, why they leave, and where retention efforts will pay off. Built end to end: data, exploratory analysis, model development, and evaluation against the decisions the model is meant to support.

## The problem

Roughly 1 in 6 employees leaves the company. Replacing an employee costs months of lost productivity, recruiting spend, and onboarding time. Retention interventions (compensation review, manager conversations, role changes) work, but only if they reach the right people before they resign. Today there is no systematic way to identify who those people are.

## What the model delivers

On held-out data of 2,000 employees, the model flags 283 as high risk. Of those flagged, 66 percent actually leave, and the flag list captures 60 percent of all leavers. In practical terms: instead of guessing across 2,000 employees, HR gets a focused list of roughly 280 where two out of three flags are real, catching the majority of departures early enough to act.

| Model | AUC-ROC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.888 | 0.673 | 0.608 | 0.639 |
| Logistic Regression (engineered features) | 0.892 | 0.676 | 0.643 | 0.659 |
| Decision Tree | 0.881 | 0.590 | 0.691 | 0.636 |
| XGBoost | 0.895 | 0.664 | 0.599 | 0.630 |

All four models perform within a narrow band. The recommendation is the engineered logistic regression: it matches the ensemble on every metric that matters, its predictions can be explained to HR and legal in plain language, and it is trivial to maintain in production.

## What drives churn

The findings below come from segmentation analysis and were independently confirmed by model attribution (SHAP). They are the actionable output of the project.

**Job satisfaction dominates everything else.** It carries roughly six times the predictive weight of the next strongest factor. The effect is sharply nonlinear: employees at the lowest satisfaction level churn at several times the company average, while the difference between satisfied and very satisfied employees is small. Implication: retention budget is most efficient when concentrated on the small deeply-dissatisfied group, not spread across mild dissatisfaction.

**Pay relative to peers matters more than pay itself.** An employee's salary compared to colleagues in the same department and age band is the second strongest signal, ahead of raw salary. Employees paid below their peer benchmark leave at elevated rates even when their absolute salary is competitive. Implication: internal pay-equity review is a churn lever independent of overall compensation levels.

**Missed promotions compound with tenure.** Going without a promotion has little effect on new employees but becomes a meaningful churn driver at three or more years of tenure. Implication: promotion-cycle reviews should specifically surface tenured employees who have been passed over.

**Early tenure is a risk window.** Churn risk is elevated in the first two years and decays after that. Onboarding and early-career engagement are where tenure-related risk concentrates.

**Overwork hurts primarily when satisfaction is already low.** Long hours alone are a weak signal; long hours combined with low satisfaction are not. Implication: workload interventions should be targeted at dissatisfied employees rather than applied broadly.

**Sales and Support churn above the company average.** Department-level effects are modest but consistent, and worth factoring into headcount planning for those teams.

## Using the model

- The flag threshold used above optimizes the balance of precision and recall. In deployment it should be tuned to intervention capacity: if HR can act on 150 people per quarter, the threshold moves up and precision rises; if the priority is catching more leavers, it moves down.
- The model's risk scores are reliable for ranking employees from highest to lowest risk. They should not be read as literal probabilities (a score of 0.7 does not mean a 70 percent chance of leaving) without an additional calibration step, which is a standard, low-effort addition if literal probabilities are needed.
- Model refresh should follow the business cycle: retrain quarterly or when satisfaction survey methodology, compensation bands, or org structure change materially.

## Methodology summary

10,000 employee records, 8 features covering demographics, compensation, tenure, satisfaction, workload, promotion history, and remote status, with a 15.7 percent churn rate. Stratified 80/20 train/test split with the test set evaluated exactly once. All preprocessing, including the peer-salary benchmark, is fit inside cross-validation pipelines so no information leaks from evaluation data into training. Four model families were tuned by cross-validated search (grid, randomized, and a 100-trial Bayesian study for XGBoost), thresholds were selected on out-of-fold predictions, and final metrics come from the untouched test set. Evaluation centers on AUC-ROC, AUC-PR, precision, and recall because accuracy is uninformative at this class balance: predicting that nobody churns scores 84 percent accuracy and delivers zero value.

## Caveats

- **The data is synthetic**, generated from a realistic but designed process. Real churn data carries measurement error, temporal drift, and censoring that this dataset does not. The findings demonstrate the methodology and the shape of the analysis, not conclusions about any actual workforce.
- **Model performance is at the ceiling of this data.** Because the generating process is known, the maximum achievable performance is measurable, and all four models reach it within sampling error. Multiple search strategies converged and selected heavily regularized configurations, which is the practical signature that remaining error is irreducible noise rather than model deficiency. On real data, the equivalent judgment rests on those indirect signatures.
- **The satisfaction signal depends on survey quality.** In production, satisfaction would come from engagement surveys, with lag, response bias, and coarser granularity than modeled here.
- **Correlation is not intervention.** The model identifies who is at risk and which factors are associated with risk. Whether raising a specific employee's satisfaction or pay causally prevents their departure requires experimental or quasi-experimental validation.

## Repository

```
.
|- fipsar_assignment.ipynb     # full notebook, data generation through calibration
|- employee_churn.csv          # generated dataset (10,000 rows)
|- prompts/                    # reusable prompts for data generation, EDA, and pipeline design
|- README.md
```

All randomness is seeded; running the notebook top to bottom reproduces every number reported.

Requirements: python >= 3.10, numpy, pandas, matplotlib, seaborn, scikit-learn, xgboost, optuna, shap.
