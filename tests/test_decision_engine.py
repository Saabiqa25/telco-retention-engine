import numpy as np
import pandas as pd
import pytest

from src.config import RetentionEconomicsConfig
from src.decision_engine import (
    apply_retention_policy, compare_all_policies, generate_retention_call_list,
    threshold_analysis, select_operating_threshold, random_policy_benchmark,
)


@pytest.fixture
def cohort():
    return pd.DataFrame({
        "customerID": [f"C{i:03d}" for i in range(1, 21)],
        "MonthlyCharges": np.linspace(120, 20, 20),
        "tenure": np.arange(1, 21),
        "Contract": ["Month-to-month"] * 10 + ["One year"] * 5 + ["Two year"] * 5,
        "Churn_Binary": [1,1,1,1,0,1,0,1,0,1, 0,0,1,0,0,0,0,1,0,0],
    })


def test_capacity_enforced(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=5)
    out = apply_retention_policy(cohort, "probability_ranking", cfg, probs)
    assert int(out["is_selected"].sum()) == 5


def test_budget_enforced(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=10, weekly_retention_budget=120)
    out = apply_retention_policy(cohort, "probability_ranking", cfg, probs)
    assert int(out["is_selected"].sum()) == 2


def test_threshold_enforced(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=20)
    out = apply_retention_policy(cohort, "probability_ranking", cfg, probs, minimum_probability=0.7)
    selected = out[out["is_selected"]]
    assert (selected["churn_probability"] >= 0.7).all()


def test_random_policy_is_seeded_random(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=5)
    a = apply_retention_policy(cohort, "random", cfg, probs, random_state=42)
    b = apply_retention_policy(cohort, "random", cfg, probs, random_state=42)
    c = apply_retention_policy(cohort, "random", cfg, probs, random_state=43)
    ids_a = set(a.loc[a["is_selected"], "customerID"])
    ids_b = set(b.loc[b["is_selected"], "customerID"])
    ids_c = set(c.loc[c["is_selected"], "customerID"])
    assert ids_a == ids_b
    assert ids_a != ids_c


def test_economic_ranking_excludes_negative_value(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=20)
    out = apply_retention_policy(cohort, "economic_ranking", cfg, probs)
    assert (out.loc[out["is_selected"], "expected_net_retention_value"] > 0).all()


def test_call_list_exact_unique_ids(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=7)
    call_list = generate_retention_call_list(cohort, probs, cfg, policy="probability_ranking")
    assert len(call_list) == 7
    assert call_list["customerID"].nunique() == 7
    assert call_list["priority_rank"].tolist() == list(range(1, 8))


def test_policy_table_structure(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=5)
    out = compare_all_policies(cohort, probs, cfg)
    assert len(out) == 5
    assert "Expected Net Value ($)" in out.columns
    assert out.iloc[0]["Contacts"] == 0


def test_threshold_selection_uses_max_net_value():
    frame = pd.DataFrame({
        "Threshold": [0.2, 0.4, 0.6],
        "Expected Net Value ($)": [100.0, 150.0, 120.0],
        "Contacts": [10, 10, 5],
    })
    assert select_operating_threshold(frame) == pytest.approx(0.4)


def test_random_benchmark_has_requested_simulations(cohort):
    probs = np.linspace(0.95, 0.05, len(cohort))
    cfg = RetentionEconomicsConfig(weekly_contact_capacity=5)
    result = random_policy_benchmark(cohort, probs, cfg, n_simulations=25)
    assert result["n_simulations"] == 25
    assert "p2_5" in result["metrics"]["Expected Net Value ($)"]
