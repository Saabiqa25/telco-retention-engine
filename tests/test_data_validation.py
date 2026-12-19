import pandas as pd
import numpy as np
import pytest

from src.data_validation import clean_and_validate, validate_operational_cohort


def base_df():
    return pd.DataFrame({
        "customerID": ["A", "B"], "gender": ["Female", "Male"], "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"], "Dependents": ["No", "No"], "tenure": [0, 5],
        "PhoneService": ["Yes", "Yes"], "MultipleLines": ["No", "Yes"],
        "InternetService": ["DSL", "Fiber optic"], "OnlineSecurity": ["No", "Yes"],
        "OnlineBackup": ["No", "Yes"], "DeviceProtection": ["No", "Yes"],
        "TechSupport": ["No", "Yes"], "StreamingTV": ["No", "Yes"],
        "StreamingMovies": ["No", "Yes"], "Contract": ["Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "No"], "PaymentMethod": ["Electronic check", "Mailed check"],
        "MonthlyCharges": [50.0, 70.0], "TotalCharges": [" ", "not-a-number"], "Churn": ["Yes", "No"],
    })


def test_domain_zero_repair_and_no_global_median_imputation():
    cleaned, log = clean_and_validate(base_df())
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert pd.isna(cleaned.loc[1, "TotalCharges"]), "Remaining missing values must be left to the training pipeline imputer"
    assert log["tenure_zero_imputed_to_zero"] == 1
    assert log["remaining_total_charges_nan_for_pipeline_imputer"] == 1


def test_target_encoding_and_unique_ids():
    cleaned, _ = clean_and_validate(base_df())
    assert cleaned["Churn_Binary"].tolist() == [1, 0]
    assert cleaned["customerID"].is_unique


def test_missing_required_column_rejected():
    df = base_df().drop(columns=["Contract"])
    with pytest.raises(ValueError):
        clean_and_validate(df)


def test_operational_cohort_does_not_require_churn():
    df = base_df().drop(columns=["Churn"])
    cleaned, warnings = validate_operational_cohort(df)
    assert len(cleaned) == 2
    assert "Churn_Binary" not in cleaned
    assert warnings == []


def test_operational_duplicate_ids_rejected():
    df = base_df().drop(columns=["Churn"])
    df.loc[1, "customerID"] = "A"
    with pytest.raises(ValueError):
        validate_operational_cohort(df)
