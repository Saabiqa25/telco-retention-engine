import pandas as pd

from src.explainability import build_reference_profile, explain_customer_prediction
from src.fairness import fairness_diagnostics
from src.preprocessing import prepare_xy
from src.utils import load_artifact


def test_fairness_groups_reconcile_to_population():
    scored = load_artifact("outputs/predictions/scored_test_customers.csv")
    call_list = load_artifact("outputs/call_lists/weekly_retention_call_list.csv")
    out = fairness_diagnostics(scored, set(call_list["customerID"].astype(str)))
    gender_total = out[out["Attribute"] == "gender"]["Customers"].sum()
    senior_total = out[out["Attribute"] == "SeniorCitizen"]["Customers"].sum()
    assert gender_total == len(scored)
    assert senior_total == len(scored)


def test_local_explanation_matches_selected_customer():
    model = load_artifact("models/final_pipeline.joblib")
    scored = load_artifact("outputs/predictions/scored_test_customers.csv")
    reference = load_artifact("outputs/manifests/explainability_reference_profile.json")
    row = scored.iloc[0]
    expl = explain_customer_prediction(model, row, reference)
    assert str(expl["customerID"]) == str(row["customerID"])
    assert abs(expl["churn_probability"] - row["churn_probability"]) < 1e-9
    assert "model perturbation" in expl["method"].lower()
