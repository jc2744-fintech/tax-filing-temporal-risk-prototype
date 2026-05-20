"""Synthetic corporate tax filing data generator.

The generator creates multi-year company filing records with rare high-risk
patterns. It is intentionally simple and transparent so the full experiment is
reproducible and runnable on a laptop.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic data generation."""

    n_companies: int = 1200
    start_year: int = 2019
    n_years: int = 5
    random_state: int = 42


def generate_synthetic_filings(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate synthetic multi-year corporate filing records.

    Parameters
    ----------
    config:
        Optional generator configuration.

    Returns
    -------
    pandas.DataFrame
        One row per company-year with numeric filing features and a binary
        ``high_risk`` target.
    """
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.random_state)

    rows: list[dict] = []
    industries = np.array(["retail", "manufacturing", "services", "logistics", "technology"])

    for company_id in range(cfg.n_companies):
        industry = rng.choice(industries)
        base_revenue = rng.lognormal(mean=13.0, sigma=0.75)
        base_margin = np.clip(rng.normal(0.16, 0.07), 0.03, 0.35)
        compliance_quality = rng.beta(8, 2)
        latent_risk = rng.beta(1.2, 12.0)
        prior_revenue = base_revenue
        prior_deduction_ratio = np.clip(rng.normal(0.42, 0.08), 0.15, 0.75)

        for t in range(cfg.n_years):
            year = cfg.start_year + t
            growth = rng.normal(0.04, 0.13)
            revenue = max(25_000.0, prior_revenue * (1.0 + growth))
            deduction_ratio = np.clip(prior_deduction_ratio + rng.normal(0.0, 0.035), 0.1, 0.9)
            deductions = revenue * deduction_ratio
            payroll = revenue * np.clip(rng.normal(0.22, 0.08), 0.03, 0.55)
            related_party_txn = revenue * np.clip(rng.gamma(1.2, 0.025), 0.0, 0.35)
            taxable_income = max(0.0, revenue - deductions - payroll * 0.25)
            tax_paid = taxable_income * np.clip(rng.normal(0.20, 0.035), 0.08, 0.30)
            filing_delay_days = max(0.0, rng.normal(7, 12) + (1.0 - compliance_quality) * 20)
            amended_return = rng.binomial(1, 0.04 + (1.0 - compliance_quality) * 0.12)

            # Inject a small number of risky behavioral shocks. These shocks are
            # intentionally not identical to the final label rule, which prevents
            # the experiment from becoming a trivial deterministic task.
            risk_shock = rng.random() < (0.025 + latent_risk * 0.22)
            if risk_shock and t > 0:
                deductions *= rng.uniform(1.15, 1.65)
                related_party_txn *= rng.uniform(1.8, 3.8)
                tax_paid *= rng.uniform(0.45, 0.85)
                filing_delay_days += rng.uniform(20, 80)
                amended_return = 1 if rng.random() < 0.55 else amended_return

            tax_to_revenue = tax_paid / max(revenue, 1.0)
            deduction_to_revenue = deductions / max(revenue, 1.0)
            related_party_ratio = related_party_txn / max(revenue, 1.0)
            deduction_jump = deduction_to_revenue - prior_deduction_ratio
            revenue_change = (revenue - prior_revenue) / max(prior_revenue, 1.0)

            risk_score = (
                1.8 * max(deduction_jump, 0)
                + 2.2 * max(related_party_ratio - 0.08, 0)
                + 1.5 * max(0.025 - tax_to_revenue, 0)
                + 0.015 * max(filing_delay_days - 20, 0)
                + 0.6 * amended_return
                + 0.8 * max(-revenue_change - 0.2, 0)
                + rng.normal(0, 0.12)
            )
            high_risk = int(risk_score > 0.95)

            rows.append(
                {
                    "company_id": company_id,
                    "year": year,
                    "industry": industry,
                    "revenue": revenue,
                    "deductions": deductions,
                    "payroll": payroll,
                    "related_party_txn": related_party_txn,
                    "tax_paid": tax_paid,
                    "filing_delay_days": filing_delay_days,
                    "amended_return": amended_return,
                    "high_risk": high_risk,
                }
            )

            prior_revenue = revenue
            prior_deduction_ratio = deduction_to_revenue

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_synthetic_filings()
    print(df.head())
    print("Rows:", len(df), "High-risk rate:", round(df["high_risk"].mean(), 4))
