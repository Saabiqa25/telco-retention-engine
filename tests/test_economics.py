import numpy as np
import pandas as pd
import pytest

from src.config import RetentionEconomicsConfig
from src.economics import calculate_customer_economics, summarize_campaign_economics


@pytest.fixture
def customers():
    return pd.DataFrame({
        "customerID": ["C1", "C2", "C3"],
        "MonthlyCharges": [100.0, 50.0, 20.0],
        "tenure": [12, 6, 2],
        "Contract": ["Month-to-month", "One year", "Month-to-month"],
        "Churn_Binary": [1, 0, 1],
    })


def test_basic_economics(customers):
    cfg = RetentionEconomicsConfig()
    out = calculate_customer_economics(customers, np.array([0.8, 0.4, 0.1]), cfg)
    c1 = out.iloc[0]
    assert c1["estimated_monthly_margin"] == pytest.approx(60)
    assert c1["margin_at_risk"] == pytest.approx(720)
    assert c1["expected_margin_at_risk"] == pytest.approx(576)
    assert c1["expected_retained_margin"] == pytest.approx(144)
    assert c1["expected_intervention_cost"] == pytest.approx(50)
    assert c1["expected_net_retention_value"] == pytest.approx(94)


def test_break_even_not_clipped(customers):
    cfg = RetentionEconomicsConfig(retention_success_rate=0.25, contact_cost=15, retention_offer_cost=35)
    out = calculate_customer_economics(customers, np.array([0.1, 0.1, 0.1]), cfg)
    # C3 horizon margin = 20 * .6 * 12 = 144; denominator = 36; 50/36 > 1.
    c3 = out.iloc[2]
    assert c3["raw_break_even_probability"] > 1.0
    assert c3["break_even_probability"] > 1.0
    assert "Not viable even at 100%" in c3["economic_viability_reason"]


def test_break_even_success_formula(customers):
    cfg = RetentionEconomicsConfig()
    out = calculate_customer_economics(customers, np.array([0.8, 0.4, 0.1]), cfg)
    expected = 50 / (0.8 * 720)
    assert out.iloc[0]["break_even_success_rate"] == pytest.approx(expected)


def test_expected_redemption_cost_mode(customers):
    cfg = RetentionEconomicsConfig(offer_cost_mode="expected_redemption", offer_redemption_probability=0.4)
    assert cfg.total_intervention_cost_per_contact == pytest.approx(15 + 0.4 * 35)


def test_zero_contacts_summary(customers):
    cfg = RetentionEconomicsConfig()
    empty = pd.DataFrame(columns=["expected_intervention_cost", "expected_retained_margin", "expected_net_retention_value"])
    summary = summarize_campaign_economics(empty, cfg, 100)
    assert summary["customers_contacted"] == 0
    assert summary["expected_net_retention_value"] == 0
