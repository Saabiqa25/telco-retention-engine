"""Leakage-safe preprocessing and dataset partitioning."""
from typing import Tuple, Dict, List, Optional
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.config import (
    NUMERIC_COLS, CATEGORICAL_COLS, MODEL_FEATURE_COLS,
    TARGET_COL, ID_COL, RANDOM_SEED
)


def create_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_COLS),
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
    ], remainder="drop")


def stratified_train_val_test_split(df: pd.DataFrame, test_size: float = 0.20, val_size: float = 0.20, random_state: int = RANDOM_SEED) -> Dict[str, pd.DataFrame]:
    strat_col = "Churn_Binary" if "Churn_Binary" in df.columns else TARGET_COL
    train_val, test = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df[strat_col])
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=relative_val, random_state=random_state, stratify=train_val[strat_col])
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}


def prepare_xy(df: pd.DataFrame, require_target: bool = True) -> Tuple[pd.DataFrame, Optional[pd.Series], pd.Series]:
    missing = [c for c in MODEL_FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing model feature columns: {missing}")
    X = df[MODEL_FEATURE_COLS].copy()
    y = None
    if "Churn_Binary" in df.columns:
        y = df["Churn_Binary"].copy()
    elif TARGET_COL in df.columns:
        target = df[TARGET_COL].astype(str).str.strip().str.lower()
        mapped = target.map({"yes": 1, "no": 0, "1": 1, "0": 0})
        if mapped.notna().all():
            y = mapped.astype(int)
    if require_target and y is None:
        raise ValueError("Target column is required but no valid Churn/Churn_Binary target was found")
    ids = df[ID_COL].copy() if ID_COL in df.columns else pd.Series([""] * len(df), index=df.index)
    return X, y, ids


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return list(MODEL_FEATURE_COLS)
