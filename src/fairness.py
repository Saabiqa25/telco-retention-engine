"""Neutral group-performance diagnostics for model monitoring."""
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, confusion_matrix


def _group_metrics(group: pd.DataFrame, threshold: float) -> dict:
    y_prob = group["churn_probability"].to_numpy(dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    row = {
        "Customers": int(len(group)),
        "Average Predicted Churn": float(np.mean(y_prob)) if len(group) else np.nan,
        "Retention Selection Rate": float(group["is_selected"].mean()) if "is_selected" in group else np.nan,
    }
    if "Churn_Binary" in group and group["Churn_Binary"].notna().all():
        y = group["Churn_Binary"].to_numpy(dtype=int)
        row["Observed Churn Rate"] = float(y.mean())
        row["Precision @ Diagnostic Threshold"] = float(precision_score(y, y_pred, zero_division=0))
        row["Recall @ Diagnostic Threshold"] = float(recall_score(y, y_pred, zero_division=0))
        if len(np.unique(y)) == 2:
            tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
            row["False Positive Rate"] = float(fp / (fp + tn)) if (fp + tn) else 0.0
        else:
            row["False Positive Rate"] = np.nan
    if "expected_net_retention_value" in group:
        row["Average Expected Net Value ($)"] = float(group["expected_net_retention_value"].mean())
    return row


def fairness_diagnostics(scored_df: pd.DataFrame, selected_ids: Optional[set] = None, threshold: float = 0.50) -> pd.DataFrame:
    work = scored_df.copy()
    if selected_ids is None:
        selected_ids = set()
    work["is_selected"] = work["customerID"].astype(str).isin({str(x) for x in selected_ids})
    rows = []
    for attribute in ["gender", "SeniorCitizen"]:
        if attribute not in work.columns:
            continue
        for value, grp in work.groupby(attribute, dropna=False):
            rec = {"Attribute": attribute, "Group": str(value)}
            rec.update(_group_metrics(grp, threshold))
            rows.append(rec)
    return pd.DataFrame(rows)
