"""Customer-level and campaign-level retention economics."""
from typing import Dict, Any
import numpy as np
import pandas as pd

from src.config import RetentionEconomicsConfig


def calculate_customer_economics(df: pd.DataFrame, churn_probabilities, config: RetentionEconomicsConfig) -> pd.DataFrame:
    out = df.copy()
    probs = np.asarray(churn_probabilities, dtype=float)
    if len(probs) != len(out):
        raise ValueError("churn_probabilities length must match dataframe length")
    out["churn_probability"] = probs

    monthly_charges = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
    out["estimated_monthly_margin"] = monthly_charges * config.contribution_margin_rate
    out["margin_horizon_value"] = out["estimated_monthly_margin"] * config.margin_horizon_months
    # Keep margin_at_risk as the full contribution-margin horizon potentially lost if churn occurs.
    out["margin_at_risk"] = out["margin_horizon_value"]
    out["expected_margin_at_risk"] = out["churn_probability"] * out["margin_horizon_value"]
    out["expected_retained_margin"] = out["expected_margin_at_risk"] * config.retention_success_rate

    cost = float(config.total_intervention_cost_per_contact)
    out["expected_intervention_cost"] = cost
    out["expected_net_retention_value"] = out["expected_retained_margin"] - cost

    success_denom = out["churn_probability"] * out["margin_horizon_value"]
    out["break_even_success_rate"] = np.where(success_denom > 0, cost / success_denom, np.inf)

    churn_denom = out["margin_horizon_value"] * config.retention_success_rate
    out["raw_break_even_probability"] = np.where(churn_denom > 0, cost / churn_denom, np.inf)
    out["break_even_probability"] = out["raw_break_even_probability"]  # backward-compatible name, deliberately NOT clipped
    out["is_economically_viable"] = out["expected_net_retention_value"] > 0
    out["economic_viability_reason"] = np.where(
        out["raw_break_even_probability"] > 1,
        "Not viable even at 100% churn probability under current assumptions",
        np.where(out["is_economically_viable"], "Positive expected net value", "Below break-even under current assumptions")
    )
    return out


def summarize_campaign_economics(selected_customers_df: pd.DataFrame, config: RetentionEconomicsConfig, total_population_size: int) -> Dict[str, Any]:
    n = int(len(selected_customers_df))
    if n == 0:
        return {
            "customers_evaluated": int(total_population_size), "customers_contacted": 0,
            "capacity_limit": int(config.weekly_contact_capacity), "capacity_utilization_pct": 0.0,
            "total_intervention_cost": 0.0, "expected_gross_retained_margin": 0.0,
            "expected_net_retention_value": 0.0, "retained_margin_per_contact": 0.0,
            "net_value_per_contact": 0.0, "roi_pct": 0.0, "actual_churners_captured": 0,
        }
    total_cost = float(selected_customers_df["expected_intervention_cost"].sum())
    gross = float(selected_customers_df["expected_retained_margin"].sum())
    net = float(selected_customers_df["expected_net_retention_value"].sum())
    actual = int(selected_customers_df["Churn_Binary"].sum()) if "Churn_Binary" in selected_customers_df.columns else 0
    return {
        "customers_evaluated": int(total_population_size),
        "customers_contacted": n,
        "capacity_limit": int(config.weekly_contact_capacity),
        "capacity_utilization_pct": round((n / config.weekly_contact_capacity * 100) if config.weekly_contact_capacity else 0.0, 2),
        "total_intervention_cost": round(total_cost, 2),
        "expected_gross_retained_margin": round(gross, 2),
        "expected_net_retention_value": round(net, 2),
        "retained_margin_per_contact": round(gross / n, 2),
        "net_value_per_contact": round(net / n, 2),
        "roi_pct": round((net / total_cost * 100) if total_cost else 0.0, 2),
        "actual_churners_captured": actual,
    }
