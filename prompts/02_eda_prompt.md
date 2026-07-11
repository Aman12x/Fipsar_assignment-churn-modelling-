# Prompt 2: Exploratory Data Analysis

I have a binary classification dataset (employee churn, roughly 16 percent positive rate, 10,000 rows, mixed numeric and categorical features). Walk me through a professional EDA in notebook style: one cell at a time, waiting for my output before giving the next cell.

## Sequence

1. **Data validity first.** Dtypes, missing values, duplicate keys and rows, range sanity on every numeric feature, any logical constraints between columns (for example, tenure cannot exceed working years), and explicit target balance. Nothing else runs until this gate passes.
2. **Distributions and outliers.** Histograms for numeric features, IQR-based outlier counts, categorical balance. Flag skew that would matter for a linear model later.
3. **Correlation analysis.** One-hot encode categoricals, full correlation heatmap, and a ranked list of correlations with the target. Interpret both the target column and the feature-to-feature block for multicollinearity. State explicitly that Pearson understates nonlinear and non-monotonic relationships.
4. **Segmentation.** Churn rate by every feature: categorical levels directly, continuous features through sensible buckets (quantile buckets for salary, domain buckets for age, tenure, and hours). Consolidate into one figure rather than one plot per cell where reasonable.
5. **Interaction views, but gated.** Before building any two-way heatmap, apply these conditions and skip the plot if they fail:
   - There is a plausible mechanism for the interaction, not just a cross of two columns
   - Cell counts are large enough to trust the rates (print the count pivot alongside the rate pivot, treat cells under roughly 50 rows as unreliable)
   - The two-way view would deviate from what the two one-way cuts already predict additively; if the marginals explain it, the heatmap adds nothing

## Discussion expectations

- After each cell, interpret the numbers, do not just describe the chart
- Connect every EDA finding to a downstream modeling decision: metric choice under imbalance, stratification, which features need nonlinear encoding for a linear model, which engineered features are worth building, where multicollinearity will distort coefficients
- Tell me when a step is not worth doing and why. I want the minimum sufficient EDA, not a ritual
- Close with a summary of the signal structure: which features carry the load, which are weak texture, and what that implies for model family choice
