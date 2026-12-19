"""Data validation and domain-safe cleaning for the Telco churn dataset."""
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd

from src.config import MODEL_FEATURE_COLS, ID_COL, TARGET_COL

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
]


def audit_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    target_dist = df[TARGET_COL].value_counts(dropna=False).to_dict() if TARGET_COL in df.columns else {}
    total_charges_whitespace = 0
    if "TotalCharges" in df.columns:
        total_charges_whitespace = int(df["TotalCharges"].astype(str).str.strip().eq("").sum())
    return {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "missing_required_columns": missing_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[ID_COL].duplicated().sum()) if ID_COL in df.columns else None,
        "total_charges_whitespace_count": total_charges_whitespace,
        "target_distribution": {str(k): int(v) for k, v in target_dist.items()},
        "null_counts": {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
    }


def _normalize_total_charges(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    out = df.copy()
    raw = out["TotalCharges"].astype(str).str.strip()
    blank_mask = raw.isin(["", "nan", "NaN", "null", "None"])
    out["TotalCharges"] = pd.to_numeric(raw.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "null": np.nan, "None": np.nan}), errors="coerce")
    tenure_zero_mask = (pd.to_numeric(out["tenure"], errors="coerce") == 0) & out["TotalCharges"].isna()
    out.loc[tenure_zero_mask, "TotalCharges"] = 0.0
    return out, {
        "blank_total_charges_found": int(blank_mask.sum()),
        "tenure_zero_imputed_to_zero": int(tenure_zero_mask.sum()),
        "remaining_total_charges_nan_for_pipeline_imputer": int(out["TotalCharges"].isna().sum()),
    }


def clean_and_validate(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply only deterministic/domain-safe cleaning before train/validation/test split.

    Importantly, remaining numeric missing values are NOT median-imputed here; they are
    left as NaN so the sklearn Pipeline learns imputation statistics from training data only.
    """
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    initial_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=[ID_COL]).copy()

    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].map(lambda x: x.strip() if isinstance(x, str) else x)

    cleaned, tc_log = _normalize_total_charges(cleaned)
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce")
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")

    churn_str = cleaned[TARGET_COL].astype(str).str.strip().str.lower()
    invalid_targets = sorted(set(churn_str.dropna()) - {"yes", "no", "0", "1"})
    if invalid_targets:
        raise ValueError(f"Unexpected target values: {invalid_targets}")
    cleaned["Churn_Binary"] = churn_str.map({"yes": 1, "no": 0, "1": 1, "0": 0})
    if cleaned["Churn_Binary"].isna().any():
        raise ValueError("Target contains missing/unmappable values")
    cleaned["Churn_Binary"] = cleaned["Churn_Binary"].astype(int)

    if cleaned[ID_COL].isna().any() or cleaned[ID_COL].duplicated().any():
        raise ValueError("customerID must be non-null and unique after cleaning")

    log = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "duplicates_dropped": int(initial_rows - len(cleaned)),
        **tc_log,
        "churn_rate": float(cleaned["Churn_Binary"].mean()),
    }
    return cleaned, log


def validate_operational_cohort(df: pd.DataFrame, require_id: bool = True) -> Tuple[pd.DataFrame, List[str]]:
    """Validate an unlabeled cohort for live scoring. Churn is optional."""
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    required = list(MODEL_FEATURE_COLS) + ([ID_COL] if require_id else [])
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if require_id and (work[ID_COL].isna().any() or work[ID_COL].astype(str).duplicated().any()):
        raise ValueError("customerID must be present and unique")

    for col in work.select_dtypes(include="object").columns:
        work[col] = work[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    work, _ = _normalize_total_charges(work)
    work["tenure"] = pd.to_numeric(work["tenure"], errors="coerce")
    work["MonthlyCharges"] = pd.to_numeric(work["MonthlyCharges"], errors="coerce")

    warnings: List[str] = []
    if TARGET_COL in work.columns:
        churn_str = work[TARGET_COL].astype(str).str.strip().str.lower()
        mapped = churn_str.map({"yes": 1, "no": 0, "1": 1, "0": 0})
        if mapped.notna().all():
            work["Churn_Binary"] = mapped.astype(int)
        else:
            warnings.append("Churn column was present but contained unmappable values; scoring will proceed without evaluation.")
    return work, warnings
