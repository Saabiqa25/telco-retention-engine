"""Zero-cost, system-grounded decision advisor for the Streamlit DSS.

This module uses deterministic intent matching and the project's own artifacts/functions.
It does not call any external LLM or paid API. It never invents customer or outcome data.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

import pandas as pd

from src.explainability import explain_customer_prediction
from src.utils import load_artifact


PAGE_HELP: Dict[str, str] = {
    "Home": (
        "The home page summarizes the purpose of the Customer Retention DSS. It explains that churn prediction is only "
        "an input; the operating goal is to prioritize limited retention capacity toward customers with positive expected value."
    ),
    "Executive Overview": (
        "This page is the management summary. It shows how many customers were evaluated and selected, expected retained margin, "
        "expected net value, ROI, and the random-outreach benchmark."
    ),
    "Model Performance": (
        "This page checks whether the churn model is technically reliable enough to support decisions. It shows ROC-AUC, PR-AUC, "
        "Brier score, calibration, lift, confusion matrix, model comparison, and global feature importance."
    ),
    "Retention Decision Engine": (
        "This page converts churn risk into an operational retention decision. It compares alternative policies and shows the frozen "
        "capacity-constrained weekly call list."
    ),
    "Scenario Analysis": (
        "This page lets management change business assumptions such as contribution margin, retention success, contact cost, offer cost, "
        "time horizon, capacity, and minimum churn probability, then recalculates the decision through the central Python engine."
    ),
    "Customer Explorer": (
        "This page explains one customer at a time. It shows churn probability, customer economics, economic viability, and model-derived "
        "risk-increasing and risk-reducing features."
    ),
    "Fairness Diagnostics": (
        "This page compares model and selection behavior across monitored groups such as gender and SeniorCitizen. It is a descriptive "
        "diagnostic, not proof of legal fairness or causal discrimination."
    ),
    "Score New Cohort": (
        "This page scores new operational customer data. It validates an uploaded CSV, predicts churn probabilities, applies retention "
        "economics and the capacity rule, and produces a downloadable prioritized call list."
    ),
    "Model & Data Notes": (
        "This page documents dataset auditing, cleaning, model metadata, assumptions, threshold selection, reproducibility controls, "
        "and known limitations."
    ),
}


METRIC_HELP: Dict[str, str] = {
    "roc": "ROC-AUC measures how well the model ranks churners above non-churners across possible classification thresholds. Higher is better; 0.5 is random ranking.",
    "pr auc": "PR-AUC summarizes precision-recall performance and is useful when the positive class (churn) is less common than the negative class.",
    "brier": "Brier score measures the accuracy of predicted probabilities. Lower is better because it penalizes probabilities that are far from the observed outcomes.",
    "lift": "Lift compares the churn concentration in the selected group with the churn rate in the overall population. A lift of 2.5× means the selected group is about 2.5 times as concentrated with churners as untargeted selection.",
    "retained margin per contact": "Expected retained margin per contact is the total expected gross margin protected by the selected retention actions divided by the number of contacts.",
    "net value per contact": "Expected net value per contact is expected retained margin minus expected intervention cost, divided by the number of contacts.",
    "expected net value": "Expected net value is expected retained margin minus expected intervention cost. It is a pre-action estimate based on model probabilities and business assumptions, not realized profit.",
    "roi": "Expected ROI compares expected net retention value with expected intervention cost. It is scenario-based and should not be interpreted as guaranteed realized return.",
    "churn probability": "Churn probability is the model's estimated probability that a customer will churn. It is not a certainty about what that customer will do.",
    "break-even": "The break-even value identifies the minimum probability or retention success needed for an intervention to cover its expected cost under the current assumptions.",
    "calibration": "Calibration checks whether predicted probabilities behave like probabilities in practice—for example, whether customers scored around 70% churn risk churn at roughly that rate in comparable data.",
    "precision": "Precision is the share of customers predicted or selected as churners who are actually churners in labelled evaluation data.",
    "recall": "Recall is the share of all actual churners that the model or selected group captures in labelled evaluation data.",
}


def _money(value: Any) -> str:
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _pct(value: Any) -> str:
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "N/A"


def _load_default_data() -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    scored = load_artifact("outputs/predictions/scored_test_customers.csv")
    call_list = load_artifact("outputs/call_lists/weekly_retention_call_list.csv")
    metadata = load_artifact("models/model_metadata.json")
    metrics = load_artifact("outputs/metrics/model_metrics.json")
    policy = load_artifact("outputs/metrics/policy_metrics.json")
    return scored, call_list, metadata, metrics, policy


def _extract_customer_id(question: str, scored: pd.DataFrame) -> Optional[str]:
    q_upper = question.upper()
    if "customerID" not in scored.columns:
        return None
    for cid in scored["customerID"].astype(str):
        if cid.upper() in q_upper:
            return cid
    pattern = re.search(r"\b(?:\d{4}-[A-Z0-9]{4,6}|DEMO-\d{3,6})\b", q_upper)
    return pattern.group(0) if pattern else None


def _metric_answer(question: str) -> Optional[str]:
    q = question.lower()
    ordered = [
        "retained margin per contact", "net value per contact", "expected net value", "churn probability",
        "pr auc", "brier", "lift", "break-even", "calibration", "precision", "recall", "roi", "roc",
    ]
    for key in ordered:
        if key in q or (key == "pr auc" and "pr-auc" in q) or (key == "roc" and "roc-auc" in q):
            return METRIC_HELP[key]
    return None


def _customer_answer(
    question: str,
    customer_id: str,
    scored: pd.DataFrame,
    call_list: pd.DataFrame,
) -> str:
    match = scored[scored["customerID"].astype(str).str.upper() == str(customer_id).upper()]
    if match.empty:
        return (
            f"I cannot find customer {customer_id} in the customer data currently available to this page. "
            "I will not substitute a different customer. Check the ID or upload/score the relevant cohort first."
        )

    row = match.iloc[0]
    call_match = call_list[call_list["customerID"].astype(str).str.upper() == str(customer_id).upper()] if "customerID" in call_list.columns else pd.DataFrame()
    selected = not call_match.empty
    rank = int(call_match.iloc[0]["priority_rank"]) if selected and "priority_rank" in call_match.columns else None
    threshold = float(load_artifact("models/model_metadata.json")["operating_threshold"])

    lines = [
        f"Customer {customer_id} has a predicted churn probability of {_pct(row.get('churn_probability'))}.",
        f"Expected net retention value: {_money(row.get('expected_net_retention_value'))}; expected retained margin: {_money(row.get('expected_retained_margin'))}; expected intervention cost: {_money(row.get('expected_intervention_cost'))}.",
    ]

    if selected:
        lines.append(f"The customer is selected for the current retention queue{f' at priority rank {rank}' if rank is not None else ''}.")
    else:
        prob = float(row.get("churn_probability", 0.0))
        value = float(row.get("expected_net_retention_value", 0.0))
        if prob < threshold:
            lines.append(f"The customer is not selected because churn probability is below the operating threshold of {threshold:.2f}.")
        elif value <= 0:
            lines.append("The customer is not selected because expected net retention value is not positive under the current baseline assumptions.")
        else:
            lines.append("The customer is eligible but is outside the limited-capacity call list after higher-value customers are ranked first.")

    q = question.lower()
    if any(word in q for word in ["why", "factor", "risk", "explain"]):
        try:
            model = load_artifact("models/final_pipeline.joblib")
            reference = load_artifact("outputs/manifests/explainability_reference_profile.json")
            expl = explain_customer_prediction(model, row, reference, top_n=3)
            inc = expl.get("risk_increasing_features", [])
            dec = expl.get("risk_reducing_features", [])
            if inc:
                lines.append("Main model-derived risk-increasing factors: " + "; ".join(
                    f"{x['display_feature']} ({x['customer_value']})" for x in inc
                ) + ".")
            if dec:
                lines.append("Main model-derived risk-reducing factors: " + "; ".join(
                    f"{x['display_feature']} ({x['customer_value']})" for x in dec
                ) + ".")
            lines.append("These feature effects are predictive associations, not causal claims.")
        except Exception:
            lines.append("A detailed local model explanation is not available in the current runtime, but the customer economics above are authoritative.")

    if any(term in q for term in ["accepted", "accept offer", "contacted", "worked", "successful", "retained after", "intervention result"]):
        lines.append(
            "The DSS does not contain post-intervention CRM or customer-response data, so it cannot determine whether this customer was contacted, accepted an offer, or was retained because of an intervention."
        )

    return "\n\n".join(lines)


def answer_question(
    question: str,
    current_page: str,
    *,
    page_context: Optional[Dict[str, Any]] = None,
    scored_override: Optional[pd.DataFrame] = None,
    call_list_override: Optional[pd.DataFrame] = None,
) -> str:
    """Answer supported DSS questions using only project data and deterministic rules."""
    if not question or not question.strip():
        return "Please enter a question about the current page, a customer ID, model results, retention metrics, or the decision policy."

    q = question.strip()
    ql = q.lower()
    default_scored, default_call_list, metadata, metrics, policy = _load_default_data()
    scored = scored_override if scored_override is not None else default_scored
    call_list = call_list_override if call_list_override is not None else default_call_list
    context = page_context or {}

    customer_id = _extract_customer_id(q, scored)
    if customer_id:
        return _customer_answer(q, customer_id, scored, call_list)

    if any(term in ql for term in ["this page", "current page", "what does this page", "explain page", "page do"]):
        return PAGE_HELP.get(current_page, "This page is part of the Customer Retention Decision Support System.")

    if any(term in ql for term in ["accepted", "offer accepted", "contacted", "did intervention work", "actual outcome", "realized value"]):
        return (
            "The current DSS cannot know that automatically. It has no CRM, call-centre, billing, or post-intervention outcome feed. "
            "It produces predictions and expected decision value; actual customer contact, offer acceptance, retention, and realized value would require later operational data."
        )

    if any(term in ql for term in ["what does", "what is", "what's", "mean", "define", "explain metric"]):
        metric = _metric_answer(q)
        if metric:
            return metric

    if "model" in ql and any(term in ql for term in ["which", "selected", "choose", "chosen", "final"]):
        return (
            f"The final model is {metadata['model_name']} and calibration is {'enabled' if metadata.get('is_calibrated') else 'not enabled'}. "
            f"It was selected using the rule: {metadata['model_selection_rule']}. Selection was performed on validation data, not the final test set."
        )

    if any(term in ql for term in ["threshold", "minimum probability"]):
        return (
            f"The operational churn-probability threshold is {metadata['operating_threshold']:.2f}. "
            "Customers must also have positive expected net retention value and then compete for the limited contact capacity. "
            "The 0.50 threshold shown in diagnostic classification metrics is not the operating retention threshold."
        )

    if any(term in ql for term in ["capacity", "how many customers", "how many contacts"]):
        if context:
            cap = context.get("capacity")
            selected = context.get("selected_contacts")
            if cap is not None:
                return f"On the current page, capacity is {int(cap):,} contacts" + (f" and {int(selected):,} customers are selected." if selected is not None else ".")
        return f"The frozen baseline weekly retention capacity is {int(policy['capacity_limit']):,} contacts, and the current operational policy selects {int(policy['customers_contacted']):,}."

    if "assumption" in ql or (current_page == "Scenario Analysis" and any(x in ql for x in ["current", "scenario", "settings"])):
        if context:
            ordered = [
                ("Contribution margin rate", context.get("margin_rate"), "pct"),
                ("Retention success rate", context.get("success_rate"), "pct"),
                ("Contact cost", context.get("contact_cost"), "money"),
                ("Offer cost", context.get("offer_cost"), "money"),
                ("Margin horizon", context.get("horizon"), "months"),
                ("Capacity", context.get("capacity"), "count"),
                ("Minimum churn probability", context.get("threshold"), "pct"),
            ]
            parts = []
            for label, value, kind in ordered:
                if value is None:
                    continue
                if kind == "pct": parts.append(f"{label}: {_pct(value)}")
                elif kind == "money": parts.append(f"{label}: {_money(value)}")
                elif kind == "months": parts.append(f"{label}: {int(value)} months")
                else: parts.append(f"{label}: {int(value):,}")
            if parts:
                return "Current scenario assumptions — " + "; ".join(parts) + "."
        base = metadata["base_assumptions"]
        return (
            f"Baseline assumptions: contribution margin {_pct(base['contribution_margin_rate'])}; retention success {_pct(base['retention_success_rate'])}; "
            f"contact cost {_money(base['contact_cost'])}; offer cost {_money(base['retention_offer_cost'])}; margin horizon {int(base['margin_horizon_months'])} months; "
            f"weekly capacity {int(base['weekly_contact_capacity']):,}."
        )

    if any(term in ql for term in ["expected net value", "net value", "business value", "roi", "retained margin"]):
        if context and context.get("expected_net_value") is not None:
            return (
                f"Under the current page settings, expected net value is {_money(context['expected_net_value'])}. "
                + (f"Expected retained margin per contact is {_money(context['retained_margin_per_contact'])}. " if context.get("retained_margin_per_contact") is not None else "")
                + (f"Expected ROI is {float(context['roi_pct']):.2f}%." if context.get("roi_pct") is not None else "")
            )
        return (
            f"The frozen operational policy has expected net value {_money(policy['expected_net_retention_value'])}, "
            f"retained margin per contact {_money(policy['retained_margin_per_contact'])}, net value per contact {_money(policy['net_value_per_contact'])}, "
            f"and expected ROI {float(policy['roi_pct']):.2f}%. These are expected values, not realized profit."
        )

    if any(term in ql for term in ["top customer", "highest priority", "top priority", "who should", "which customer"]):
        if call_list.empty:
            return "No customers are currently selected in the available call list."
        top = call_list.head(5)
        items = []
        for _, r in top.iterrows():
            rank = int(r.get("priority_rank", len(items) + 1))
            items.append(f"#{rank} {r['customerID']} — churn risk {_pct(r['churn_probability'])}, expected net value {_money(r['expected_net_retention_value'])}")
        return "Highest-priority customers in the current call list:\n\n" + "\n".join(items)

    metric = _metric_answer(q)
    if metric:
        return metric

    if any(term in ql for term in ["performance", "how good", "accuracy", "model result"]):
        return (
            f"Final holdout performance: ROC-AUC {metrics['roc_auc']:.4f}, PR-AUC {metrics['pr_auc']:.4f}, "
            f"Brier score {metrics['brier_score']:.4f}, top-{int(metrics['top_k'])} precision {_pct(metrics['top_k_precision'])}, "
            f"and top-{int(metrics['top_k'])} lift {float(metrics['top_k_lift']):.2f}×. The project uses business value—not accuracy alone—as the operating objective."
        )

    if any(term in ql for term in ["how selected", "selection rule", "why selected", "decision rule", "policy work"]):
        return (
            f"The frozen policy first requires churn probability at or above {metadata['operating_threshold']:.2f}, then removes customers with non-positive expected net retention value, "
            f"ranks the remaining customers by expected net retention value, and selects at most {int(policy['capacity_limit']):,} customers."
        )

    if any(term in ql for term in ["what is this system", "what does the system", "purpose", "aim"]):
        return (
            "The system helps a retention manager decide which limited set of customers to contact. It combines calibrated churn probability with customer economics, intervention cost, retention assumptions, "
            "and team capacity to produce a prioritized call list. It supports the decision; it does not itself contact customers or observe post-intervention outcomes."
        )

    return (
        "I can answer questions grounded in this DSS, but I could not map that question to information the system contains. "
        "Try asking about: this page, a specific customer ID, model performance, the operating threshold, capacity, expected net value, ROI, lift, calibration, the selection rule, or why a customer was selected. "
        "I will not invent information that is outside the system."
    )
