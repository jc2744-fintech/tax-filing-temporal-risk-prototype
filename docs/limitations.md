# Limitations

- The dataset is synthetic and does not represent actual corporate filings.
- The high-risk label is generated from simplified assumptions and should not be interpreted as a real fraud or noncompliance label.
- The model does not include audit history, legal context, firm ownership networks, narrative explanations, or document text.
- The temporal split is useful but still much simpler than deployment conditions involving distribution shift and changing rules.
- Feature importance from the random forest is descriptive, not causal.
- The prototype does not address fairness, due process, appealability, or governance requirements that would be necessary in any real compliance setting.
- The evaluation uses one generated dataset. Robustness should be tested across multiple random seeds and synthetic data regimes.

This repository is intended to demonstrate a reproducible technical research implementation only.
