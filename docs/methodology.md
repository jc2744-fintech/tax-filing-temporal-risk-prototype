# Methodology

## Research question

This prototype evaluates whether temporal filing-behavior features improve rare corporate tax filing risk scoring compared with a static one-year model.

## Data generation

The repository uses synthetic company-year filing records. Each company is assigned an industry, revenue scale, margin tendency, and latent compliance profile. For each year, the generator creates revenue, deductions, payroll, related-party transactions, tax paid, filing delay, and amendment status.

A minority of company-year records receive behavioral shocks, such as sharp deduction growth, related-party transaction spikes, lower tax-to-revenue ratios, or long filing delays. The final label is generated from a noisy combination of these behaviors. This keeps the task reproducible while avoiding claims about real firms or actual tax outcomes.

## Feature engineering

The baseline feature set contains current-year filing attributes and ratio features:

- deduction-to-revenue ratio
- tax-paid-to-revenue ratio
- related-party-transaction-to-revenue ratio
- payroll-to-revenue ratio
- expense-pressure ratio

The improved feature set adds year-over-year change features:

- revenue growth
- deduction-ratio change
- tax-ratio change
- related-party-ratio change
- expense-pressure change

## Models

### Baseline

The baseline model is class-balanced logistic regression. It is intentionally simple, interpretable, and appropriate as a static tabular benchmark.

### Improved method

The improved model is a class-balanced random forest trained on both static and temporal features. The purpose is not to claim a state-of-the-art fraud model, but to test whether lightweight nonlinear modeling plus temporal behavior features can improve ranking quality.

## Evaluation design

The train/test split is time-based. Earlier years are used for training and the most recent year is reserved for testing. This is more realistic than a random row split because risk scoring is usually applied to future filings.

Metrics include:

- ROC-AUC
- average precision
- precision
- recall
- F1 score
- confusion matrix

Average precision is especially relevant because the positive class is rare.

## Reproducibility

The synthetic generator uses a fixed random seed. Running `python experiments/run_experiment.py` regenerates the data, retrains both models, evaluates the results, and writes metrics and plots to `outputs/`.
