import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.config import FINAL_MODEL_PATH, MODEL_METADATA_PATH, RetentionEconomicsConfig
from src.data_validation import validate_operational_cohort
from src.decision_engine import generate_retention_call_list, score_new_cohort
from src.preprocessing import prepare_xy
from src.utils import load_artifact


def test_model_artifact_loads_and_metadata_versions_exist():
    model = load_artifact(FINAL_MODEL_PATH)
    meta = load_artifact(MODEL_METADATA_PATH)
    assert hasattr(model, "predict_proba")
    assert meta["model_name"]
    assert meta["environment_versions"]["sklearn"]
    assert meta["dataset_sha256"]


def test_model_probabilities_are_valid():
    model = load_artifact(FINAL_MODEL_PATH)
    df = pd.read_csv("data/processed/cleaned_telco_churn.csv").head(25)
    X, _, _ = prepare_xy(df)
    probs = model.predict_proba(X)[:, 1]
    assert np.isfinite(probs).all()
    assert ((probs >= 0) & (probs <= 1)).all()


def test_call_list_reconciles_to_policy_metrics():
    call_list = load_artifact("outputs/call_lists/weekly_retention_call_list.csv")
    policy = load_artifact("outputs/metrics/policy_metrics.json")
    assert len(call_list) == policy["customers_contacted"]
    assert float(call_list["expected_intervention_cost"].sum()) == pytest.approx(policy["total_intervention_cost"], abs=0.02)
    assert float(call_list["expected_retained_margin"].sum()) == pytest.approx(policy["expected_gross_retained_margin"], abs=0.02)
    assert float(call_list["expected_net_retention_value"].sum()) == pytest.approx(policy["expected_net_retention_value"], abs=0.02)


def test_capacity_never_exceeded_in_canonical_call_list():
    call_list = load_artifact("outputs/call_lists/weekly_retention_call_list.csv")
    policy = load_artifact("outputs/metrics/policy_metrics.json")
    assert len(call_list) <= policy["capacity_limit"]


def test_exact_customer_ids_exist_in_scored_test():
    call_list = load_artifact("outputs/call_lists/weekly_retention_call_list.csv")
    scored = load_artifact("outputs/predictions/scored_test_customers.csv")
    assert set(call_list["customerID"].astype(str)).issubset(set(scored["customerID"].astype(str)))


def test_unlabeled_cohort_scoring():
    model = load_artifact(FINAL_MODEL_PATH)
    df = pd.read_csv("data/processed/cleaned_telco_churn.csv").head(30).drop(columns=["Churn", "Churn_Binary"])
    cohort, _ = validate_operational_cohort(df)
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=10)
    scored, call_list = score_new_cohort(model, cohort, cfg, minimum_probability=0.0)
    assert len(scored) == 30
    assert len(call_list) <= 10
    assert "churn_probability" in scored.columns


def test_manifest_matches_metadata():
    manifest = load_artifact("outputs/manifests/run_manifest.json")
    meta = load_artifact("models/model_metadata.json")
    assert manifest["selected_model"] == meta["model_name"]
    assert manifest["operating_threshold"] == pytest.approx(meta["operating_threshold"])
    assert manifest["raw_dataset_sha256"] == meta["dataset_sha256"]
