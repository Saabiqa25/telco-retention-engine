"""Probability calibration utilities."""
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss


def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y_true": np.asarray(y_true), "y_prob": np.asarray(y_prob)})
    q = min(n_bins, max(1, frame["y_prob"].nunique()))
    try:
        frame["bin"] = pd.qcut(frame["y_prob"], q=q, duplicates="drop")
    except ValueError:
        frame["bin"] = "all"
    grouped = frame.groupby("bin", observed=False).agg(
        count=("y_true", "size"),
        mean_predicted_probability=("y_prob", "mean"),
        empirical_churn_rate=("y_true", "mean"),
    ).reset_index(drop=True)
    grouped["absolute_gap"] = (grouped["empirical_churn_rate"] - grouped["mean_predicted_probability"]).abs()
    return grouped


def assess_calibration(y_true, y_prob, n_bins: int = 10) -> Dict[str, Any]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    table = calibration_table(y_true, y_prob, n_bins=n_bins)
    ece = float((table["count"] / max(len(y_true), 1) * table["absolute_gap"]).sum())
    return {
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(ece, 4),
        "n_bins": int(len(table)),
        "table": table.to_dict(orient="records"),
    }


def fit_calibrated_model(base_pipeline: Any, X_train: pd.DataFrame, y_train: pd.Series, method: str = "sigmoid", cv: int = 5) -> Any:
    calibrated = CalibratedClassifierCV(estimator=base_pipeline, method=method, cv=cv)
    calibrated.fit(X_train, y_train)
    return calibrated
