# Prompt 1: Synthetic Dataset Generation

Write a Python script using pandas and numpy to generate a synthetic dataset of 10,000 employees for an employee churn prediction model. Use np.random.seed(42) for reproducibility.

## Required columns

The DataFrame must contain exactly these columns: employee_id, department, age, years_at_company, monthly_salary, job_satisfaction, average_weekly_hours, promotion_last_3_years, remote_work, left_company (target).

## Feature generation

- employee_id: unique integers 1000 to 10999
- department: sampled from ['Sales', 'Engineering', 'Marketing', 'HR', 'Finance', 'Operations', 'Support'] with non-uniform probabilities
- age: integer, approximately normal, clipped to 22 to 65, mean around 38
- years_at_company: integer 0 to 40, capped at age minus 21
- monthly_salary: float roughly 3,000 to 20,000, correlated with age, years_at_company, and department, with noise
- job_satisfaction: integer 1 to 5
- average_weekly_hours: float roughly 35 to 65, centered near 42
- promotion_last_3_years: binary, more likely with higher satisfaction and tenure
- remote_work: binary

## Target generation

Make the target realistic and not trivially learnable.

1. Build a churn risk score as a nonlinear function with interactions, not a simple weighted sum:
   - Low job_satisfaction sharply increases risk. Use a nonlinear term such as (4 - job_satisfaction)**2.
   - average_weekly_hours matters more when satisfaction is low. Multiply an overwork term by a low-satisfaction term.
   - Very low years_at_company (0 to 2) raises risk, decaying with tenure. Use something like np.exp(-years_at_company/3).
   - Being underpaid relative to peers in the same department and age band raises risk. Compute a salary residual against the peer-group mean, not raw salary.
   - promotion_last_3_years == 0 adds risk, but only meaningfully at 3 or more years of tenure (interaction).
   - remote_work slightly reduces risk.
   - Add a small effect for Sales and Support.
2. Standardize the score, then add Gaussian noise to the logit. Choose the noise scale and signal coefficient deliberately: they set the Bayes-optimal ceiling for any downstream model. As reference points, sigma 1.2 with coefficient 1.1 yields an oracle AUC near 0.75, and sigma 0.5 with coefficient 1.8 yields an oracle AUC near 0.89.
3. Convert to probability with a sigmoid and tune the intercept so overall churn lands between 15 and 18 percent.
4. Sample the label with np.random.binomial(1, p). Never threshold on 0.5.

## Leakage requirement

Do not include the risk score, probability, or salary residual as columns in the final DataFrame. Expose only the observable features and left_company. Add a comment noting these intermediate quantities are dropped to avoid target leakage.

## Deliverables

- A single runnable script that writes employee_churn.csv
- Printed diagnostics: shape, overall churn rate, churn rate by department, churn rate by job_satisfaction
- Report the achieved churn rate and adjust the intercept if outside the target band
