"""
Model Evaluation and Diagnostics Module.
Computes ROC-AUC, PR-AUC, Brier score, top-k recall/precision, lift, and confusion matrix.
"""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    top_k: int = 250
) -> Dict[str, Any]:
    """
    Evaluates binary predictions across probabilistic, threshold-dependent, and capacity-constrained metrics.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Top-K Operational Metrics
    n_samples = len(y_true)
    k_actual = min(top_k, n_samples)
    top_k_indices = np.argsort(y_prob)[::-1][:k_actual]
    top_k_actual_churners = int(y_true[top_k_indices].sum())
    total_churners = int(y_true.sum())
    
    top_k_precision = float(top_k_actual_churners / k_actual) if k_actual > 0 else 0.0
    top_k_recall = float(top_k_actual_churners / total_churners) if total_churners > 0 else 0.0
    overall_base_rate = float(total_churners / n_samples) if n_samples > 0 else 0.0
    top_k_lift = float(top_k_precision / overall_base_rate) if overall_base_rate > 0 else 1.0

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "threshold": threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "top_k": k_actual,
        "top_k_churners_captured": top_k_actual_churners,
        "top_k_precision": round(top_k_precision, 4),
        "top_k_recall": round(top_k_recall, 4),
        "top_k_lift": round(top_k_lift, 4)
    }

def compute_lift_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """
    Computes decile-based cumulative lift and gain table.
    """
    df = pd.DataFrame({"y_true": y_true, "y_prob": y_prob})
    df = df.sort_values(by="y_prob", ascending=False).reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, q=bins, labels=False) + 1
    
    total_churners = df["y_true"].sum()
    summary = []
    
    cum_contacts = 0
    cum_churners = 0
    total_pop = len(df)
    
    for decile, grp in df.groupby("decile"):
        n_contacts = len(grp)
        n_churners = grp["y_true"].sum()
        cum_contacts += n_contacts
        cum_churners += n_churners
        
        churn_rate = n_churners / n_contacts if n_contacts > 0 else 0
        cum_churn_rate = cum_churners / cum_contacts if cum_contacts > 0 else 0
        gain = cum_churners / total_churners if total_churners > 0 else 0
        lift = cum_churn_rate / (total_churners / total_pop) if total_churners > 0 else 1.0
        
        summary.append({
            "decile": decile,
            "contacts": n_contacts,
            "churners": int(n_churners),
            "churn_rate": round(churn_rate, 4),
            "cum_contacts": cum_contacts,
            "cum_churners": int(cum_churners),
            "cum_gain": round(gain, 4),
            "cum_lift": round(lift, 4)
        })
        
    return pd.DataFrame(summary)
