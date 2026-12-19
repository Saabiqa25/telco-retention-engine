"""Retention policy selection, operating-point analysis, and operational call-list generation."""
from typing import Optional, Iterable, Dict, Any
import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, RANDOM_POLICY_SIMULATIONS, RetentionEconomicsConfig
from src.economics import calculate_customer_economics, summarize_campaign_economics


def _budgeted_indices(ranked: pd.DataFrame, config: RetentionEconomicsConfig) -> list:
    capacity = max(0, int(config.weekly_contact_capacity))
    if capacity == 0 or ranked.empty:
        return []
    if config.weekly_retention_budget is None:
        return list(ranked.index[:capacity])
    selected = []
    running = 0.0
    for idx, row in ranked.iterrows():
        cost = float(row["expected_intervention_cost"])
        if len(selected) >= capacity:
            break
        if running + cost > float(config.weekly_retention_budget):
            continue
        selected.append(idx)
        running += cost
    return selected


def apply_retention_policy(
    df: pd.DataFrame,
    policy_name: str,
    config: RetentionEconomicsConfig,
    churn_probabilities=None,
    minimum_probability: float = 0.0,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    if churn_probabilities is None:
        churn_probabilities = np.zeros(len(df), dtype=float)
    econ = calculate_customer_economics(df, churn_probabilities, config)
    econ["policy_rank"] = np.nan
    econ["is_selected"] = False
    econ["selection_reason"] = "Not selected by policy"

    if policy_name == "no_intervention" or config.weekly_contact_capacity <= 0:
        econ["selection_reason"] = "No intervention or zero capacity"
        return econ

    eligible = econ[econ["churn_probability"] >= float(minimum_probability)].copy()

    if policy_name == "random":
        ranked = eligible.sample(frac=1.0, random_state=random_state)
    elif policy_name == "heuristic_rule":
        median_charge = float(econ["MonthlyCharges"].median())
        mask = (
            eligible["Contract"].astype(str).str.lower().eq("month-to-month")
            & (pd.to_numeric(eligible["tenure"], errors="coerce") <= 12)
            & (pd.to_numeric(eligible["MonthlyCharges"], errors="coerce") >= median_charge)
        )
        ranked = eligible[mask].sort_values(["MonthlyCharges", "tenure", "customerID"], ascending=[False, True, True])
    elif policy_name == "probability_ranking":
        ranked = eligible.sort_values(["churn_probability", "MonthlyCharges", "customerID"], ascending=[False, False, True])
    elif policy_name == "economic_ranking":
        ranked = eligible[eligible["expected_net_retention_value"] > 0].sort_values(
            ["expected_net_retention_value", "churn_probability", "customerID"], ascending=[False, False, True]
        )
    else:
        raise ValueError(f"Unknown policy name: {policy_name}")

    ranked = ranked.copy()
    ranked["policy_rank"] = np.arange(1, len(ranked) + 1)
    econ.loc[ranked.index, "policy_rank"] = ranked["policy_rank"]
    selected = _budgeted_indices(ranked, config)
    econ.loc[selected, "is_selected"] = True
    econ.loc[selected, "selection_reason"] = f"Prioritized by {policy_name}"
    below_threshold = econ["churn_probability"] < float(minimum_probability)
    econ.loc[below_threshold, "selection_reason"] = f"Below operating threshold {minimum_probability:.2f}"
    if policy_name == "economic_ranking":
        nonviable = econ["expected_net_retention_value"] <= 0
        econ.loc[nonviable & ~econ["is_selected"], "selection_reason"] = "Negative expected net retention value"
    return econ


def _policy_record(display_name: str, evaluated: pd.DataFrame, config: RetentionEconomicsConfig) -> Dict[str, Any]:
    selected = evaluated[evaluated["is_selected"]]
    summary = summarize_campaign_economics(selected, config, len(evaluated))
    total_churners = int(evaluated["Churn_Binary"].sum()) if "Churn_Binary" in evaluated.columns else 0
    hit = summary["actual_churners_captured"]
    precision = hit / summary["customers_contacted"] if summary["customers_contacted"] else 0.0
    recall = hit / total_churners if total_churners else 0.0
    base_rate = total_churners / len(evaluated) if len(evaluated) else 0.0
    lift = precision / base_rate if base_rate else 0.0
    return {
        "Policy": display_name,
        "Contacts": summary["customers_contacted"],
        "Capacity Util %": summary["capacity_utilization_pct"],
        "Actual Churners Hit": hit,
        "Contact Precision": round(precision, 4),
        "Churn Recall": round(recall, 4),
        "Lift at Capacity": round(lift, 4),
        "Intervention Cost ($)": summary["total_intervention_cost"],
        "Expected Retained Margin ($)": summary["expected_gross_retained_margin"],
        "Expected Net Value ($)": summary["expected_net_retention_value"],
        "Retained Margin / Contact ($)": summary["retained_margin_per_contact"],
        "Net Value / Contact ($)": summary["net_value_per_contact"],
        "ROI %": summary["roi_pct"],
    }


def compare_all_policies(df: pd.DataFrame, churn_probabilities, config: RetentionEconomicsConfig, minimum_probability: float = 0.0) -> pd.DataFrame:
    policies = [
        ("Policy 0: No Intervention", "no_intervention"),
        ("Policy 1: Random Outreach", "random"),
        ("Policy 2: Business Rule (Heuristic)", "heuristic_rule"),
        ("Policy 3: Churn Risk Prioritization", "probability_ranking"),
        ("Policy 4: Economic Value Maximization", "economic_ranking"),
    ]
    rows = []
    for display, code in policies:
        evaluated = apply_retention_policy(df, code, config, churn_probabilities, minimum_probability=minimum_probability)
        rows.append(_policy_record(display, evaluated, config))
    return pd.DataFrame(rows)


def threshold_analysis(
    df: pd.DataFrame,
    churn_probabilities,
    config: RetentionEconomicsConfig,
    thresholds: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    records = []
    for threshold in thresholds:
        evaluated = apply_retention_policy(
            df, "economic_ranking", config, churn_probabilities, minimum_probability=float(threshold)
        )
        rec = _policy_record("Economic Value Maximization", evaluated, config)
        rec["Threshold"] = float(threshold)
        rec["Eligible Above Threshold"] = int((np.asarray(churn_probabilities) >= threshold).sum())
        records.append(rec)
    return pd.DataFrame(records).sort_values("Threshold").reset_index(drop=True)


def select_operating_threshold(threshold_df: pd.DataFrame) -> float:
    """Select threshold on validation data: max net value, then lower contacts, then higher threshold."""
    if threshold_df.empty:
        return 0.0
    ranked = threshold_df.sort_values(
        ["Expected Net Value ($)", "Contacts", "Threshold"],
        ascending=[False, True, False],
    )
    return float(ranked.iloc[0]["Threshold"])


def capacity_analysis(df: pd.DataFrame, churn_probabilities, config: RetentionEconomicsConfig, capacities: Optional[Iterable[int]] = None, minimum_probability: float = 0.0) -> pd.DataFrame:
    if capacities is None:
        capacities = range(25, max(25, min(len(df), 500)) + 1, 25)
    rows = []
    for capacity in capacities:
        cfg = RetentionEconomicsConfig(
            contribution_margin_rate=config.contribution_margin_rate,
            retention_success_rate=config.retention_success_rate,
            contact_cost=config.contact_cost,
            retention_offer_cost=config.retention_offer_cost,
            margin_horizon_months=config.margin_horizon_months,
            weekly_contact_capacity=int(capacity),
            weekly_retention_budget=config.weekly_retention_budget,
            offer_cost_mode=config.offer_cost_mode,
            offer_redemption_probability=config.offer_redemption_probability,
        )
        evaluated = apply_retention_policy(df, "economic_ranking", cfg, churn_probabilities, minimum_probability=minimum_probability)
        rec = _policy_record("Economic Value Maximization", evaluated, cfg)
        rec["Capacity"] = int(capacity)
        rows.append(rec)
    return pd.DataFrame(rows)


def random_policy_benchmark(
    df: pd.DataFrame,
    churn_probabilities,
    config: RetentionEconomicsConfig,
    n_simulations: int = RANDOM_POLICY_SIMULATIONS,
    minimum_probability: float = 0.0,
    random_seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    rows = []
    for i in range(int(n_simulations)):
        evaluated = apply_retention_policy(
            df, "random", config, churn_probabilities,
            minimum_probability=minimum_probability,
            random_state=random_seed + i,
        )
        rows.append(_policy_record("Random", evaluated, config))
    sim = pd.DataFrame(rows)
    metrics = ["Expected Net Value ($)", "Retained Margin / Contact ($)", "Net Value / Contact ($)", "Actual Churners Hit"]
    summary = {"n_simulations": int(n_simulations), "random_seed": int(random_seed), "metrics": {}}
    for col in metrics:
        summary["metrics"][col] = {
            "mean": round(float(sim[col].mean()), 4),
            "p2_5": round(float(sim[col].quantile(0.025)), 4),
            "p97_5": round(float(sim[col].quantile(0.975)), 4),
        }
    return summary


def generate_retention_call_list(
    df: pd.DataFrame,
    churn_probabilities,
    config: RetentionEconomicsConfig,
    policy: str = "economic_ranking",
    minimum_probability: float = 0.0,
) -> pd.DataFrame:
    evaluated = apply_retention_policy(df, policy, config, churn_probabilities, minimum_probability=minimum_probability)
    selected = evaluated[evaluated["is_selected"]].sort_values("policy_rank").copy()
    selected["priority_rank"] = np.arange(1, len(selected) + 1)
    selected["key_explanation"] = selected.apply(
        lambda r: (
            f"Risk {r['churn_probability']:.1%}; {r.get('Contract', 'N/A')} contract; "
            f"tenure {r.get('tenure', 'N/A')} months; expected net value ${r['expected_net_retention_value']:.2f}."
        ), axis=1
    )
    cols = [
        "priority_rank", "customerID", "churn_probability", "MonthlyCharges", "Contract", "tenure",
        "margin_at_risk", "expected_margin_at_risk", "expected_retained_margin",
        "expected_intervention_cost", "expected_net_retention_value",
        "break_even_success_rate", "raw_break_even_probability", "is_economically_viable",
        "economic_viability_reason", "selection_reason", "key_explanation",
    ]
    if "Churn_Binary" in selected.columns:
        cols.append("Churn_Binary")
    return selected[[c for c in cols if c in selected.columns]].reset_index(drop=True)


def score_new_cohort(model, cohort_df: pd.DataFrame, config: RetentionEconomicsConfig, minimum_probability: float = 0.0):
    from src.preprocessing import prepare_xy
    X, _, _ = prepare_xy(cohort_df, require_target=False)
    probs = model.predict_proba(X)[:, 1]
    scored = calculate_customer_economics(cohort_df, probs, config)
    call_list = generate_retention_call_list(cohort_df, probs, config, minimum_probability=minimum_probability)
    return scored, call_list
