"""Model-derived global and local explainability without overstating causal meaning."""
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import MODEL_FEATURE_COLS, NUMERIC_COLS, CATEGORICAL_COLS, RANDOM_SEED


def business_feature_label(name: str) -> str:
    labels = {
        "SeniorCitizen": "Senior Citizen Status", "tenure": "Customer Tenure",
        "MonthlyCharges": "Monthly Charges", "TotalCharges": "Total Charges",
        "Contract": "Contract Type", "InternetService": "Internet Service",
        "PaymentMethod": "Payment Method", "TechSupport": "Tech Support",
        "OnlineSecurity": "Online Security", "PaperlessBilling": "Paperless Billing",
    }
    return labels.get(name, name.replace("_", " ").title())


def compute_global_permutation_importance(model, X_eval: pd.DataFrame, y_eval: pd.Series, n_repeats: int = 10) -> pd.DataFrame:
    result = permutation_importance(
        model, X_eval[MODEL_FEATURE_COLS], y_eval, scoring="roc_auc",
        n_repeats=n_repeats, random_state=RANDOM_SEED, n_jobs=-1,
    )
    out = pd.DataFrame({
        "feature": MODEL_FEATURE_COLS,
        "display_feature": [business_feature_label(c) for c in MODEL_FEATURE_COLS],
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    out["importance"] = out["importance_mean"]
    return out


def build_reference_profile(reference_df: pd.DataFrame) -> Dict[str, Any]:
    ref: Dict[str, Any] = {}
    for col in NUMERIC_COLS:
        ref[col] = float(pd.to_numeric(reference_df[col], errors="coerce").median())
    for col in CATEGORICAL_COLS:
        modes = reference_df[col].dropna().mode()
        ref[col] = modes.iloc[0] if not modes.empty else None
    return ref


def explain_customer_prediction(model, customer_series: pd.Series, reference_profile: Dict[str, Any], top_n: int = 5) -> Dict[str, Any]:
    row = pd.DataFrame([{c: customer_series.get(c, np.nan) for c in MODEL_FEATURE_COLS}])
    base_prob = float(model.predict_proba(row)[:, 1][0])
    contributions = []
    for feature in MODEL_FEATURE_COLS:
        altered = row.copy()
        altered.at[0, feature] = reference_profile.get(feature)
        reference_prob = float(model.predict_proba(altered)[:, 1][0])
        contribution = base_prob - reference_prob
        contributions.append({
            "feature": feature,
            "display_feature": business_feature_label(feature),
            "customer_value": customer_series.get(feature),
            "reference_value": reference_profile.get(feature),
            "probability_contribution": contribution,
            "direction": "increases risk" if contribution > 0 else "reduces risk" if contribution < 0 else "neutral",
        })
    contrib_df = pd.DataFrame(contributions)
    risk = contrib_df[contrib_df["probability_contribution"] > 0].sort_values("probability_contribution", ascending=False).head(top_n)
    protective = contrib_df[contrib_df["probability_contribution"] < 0].sort_values("probability_contribution").head(top_n)
    return {
        "customerID": customer_series.get("customerID", "N/A"),
        "churn_probability": base_prob,
        "risk_increasing_features": risk.to_dict(orient="records"),
        "risk_reducing_features": protective.to_dict(orient="records"),
        "method": "One-feature-at-a-time model perturbation relative to a training reference profile",
        "disclaimer": "Predictive, observational explanation; feature contributions are not causal treatment effects.",
    }
