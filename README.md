# Tax Filing Temporal Risk Prototype

A lightweight research prototype for **temporal corporate tax filing risk scoring**. The project compares a simple baseline model against an improved method that uses filing-to-filing behavioral change features and class-imbalance handling.

This repository is designed to run on a laptop in a few minutes using synthetic data. It is not a production fraud system and should not be used for real compliance decisions.

## Project overview

Corporate tax-fraud and compliance-risk detection often involves tabular records where high-risk cases are rare and behavior changes over time. This prototype studies one narrow question:

> Can temporal inconsistency features from consecutive corporate filings improve risk scoring compared with a static one-year baseline?

The repository generates synthetic corporate filing histories, builds static and temporal features, trains two models, evaluates them, and writes plots and metrics to the `outputs/` directory.

## Research problem

The narrow research problem is **detecting rare high-risk corporate filing patterns from synthetic multi-year filing records, with special attention to temporal changes in reported revenue, deductions, payroll, tax paid, and related-party transactions**.

The baseline uses only current-year filing attributes. The improved method adds year-over-year change features and class-balanced learning.

## Why the topic matters

Tax compliance risk scoring is a practical research area because suspicious filings are usually uncommon, labels may be noisy, and static snapshots can miss sudden behavioral shifts. A focused prototype is useful for testing whether temporal features add measurable value before moving to larger datasets or more complex models.

## Repository structure

```text
tax-filing-temporal-risk-prototype/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

The experiment creates:

```text
outputs/metrics.json
outputs/roc_curve.png
outputs/precision_recall_curve.png
outputs/feature_importance.png
```

## Methodology summary

1. Generate synthetic corporate filing histories for multiple companies over several tax years.
2. Inject rare high-risk patterns such as sharp deduction increases, unstable tax-to-revenue ratios, related-party transaction spikes, and abnormal expense growth.
3. Split data by time: earlier years for training and the most recent year for testing.
4. Train a baseline logistic regression model using current-year features only.
5. Train an improved class-balanced random forest using current-year and temporal change features.
6. Compare ROC-AUC, average precision, F1 score, recall, precision, and confusion matrices.

## Example output

A typical run prints a comparison like this:

```text
Baseline ROC-AUC: 0.82
Improved ROC-AUC: 0.90
Baseline Average Precision: 0.31
Improved Average Precision: 0.47
```

Exact values may differ slightly by Python and dependency versions, but the fixed random seed should keep the results stable.

## Limitations

The data is synthetic, the risk labels are generated from simplified rules, and the model does not represent a real audit or enforcement workflow. The prototype is intended to demonstrate a reproducible research implementation, not to make real-world determinations.

## Future work

Future versions could evaluate robustness under label noise, add text-derived features from filing explanations, test calibration quality, compare time-aware cross-validation strategies, and use public procurement or tax-adjacent datasets where legally and ethically appropriate.

## Disclaimer

This is a research prototype. It is not legal, accounting, tax, or compliance advice. It should not be used to score real taxpayers, firms, or filings.
