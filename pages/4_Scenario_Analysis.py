import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from src.config import RetentionEconomicsConfig
from src.decision_engine import compare_all_policies, generate_retention_call_list
from src.economics import calculate_customer_economics
from src.ui_helpers import (
    load_core_outputs,
    money,
    render_ai_advisor,
)

st.set_page_config(page_title="Scenario Analysis | Retention DSS", layout="wide")
data = load_core_outputs()
scored = data["scored_test"].copy()
meta = data["metadata"]
probs = scored["churn_probability"].to_numpy()
base = meta["base_assumptions"]

st.title("🧮 Scenario Analysis")
st.caption("Change economic assumptions and capacity; all calculations run through the central Python decision engine")

with st.sidebar:
    st.header("Scenario assumptions")
    margin_rate = st.slider("Contribution margin rate", 0.10, 0.95, float(base["contribution_margin_rate"]), 0.05)
    success_rate = st.slider("Retention success rate", 0.01, 0.80, float(base["retention_success_rate"]), 0.01)
    contact_cost = st.number_input("Contact cost ($)", min_value=0.0, value=float(base["contact_cost"]), step=1.0)
    offer_cost = st.number_input("Offer cost ($)", min_value=0.0, value=float(base["retention_offer_cost"]), step=1.0)
    horizon = st.slider("Margin horizon (months)", 1, 36, int(base["margin_horizon_months"]))
    capacity = st.slider("Weekly capacity", 0, min(1000, len(scored)), int(base["weekly_contact_capacity"]), 10)
    threshold = st.slider("Minimum churn probability", 0.0, 0.95, float(meta["operating_threshold"]), 0.01)

cfg = RetentionEconomicsConfig(
    contribution_margin_rate=margin_rate,
    retention_success_rate=success_rate,
    contact_cost=contact_cost,
    retention_offer_cost=offer_cost,
    margin_horizon_months=horizon,
    weekly_contact_capacity=capacity,
)

policies = compare_all_policies(scored, probs, cfg, minimum_probability=threshold)
call_list = generate_retention_call_list(scored, probs, cfg, minimum_probability=threshold)
econ = calculate_customer_economics(scored, probs, cfg)
selected = econ[econ["customerID"].astype(str).isin(set(call_list["customerID"].astype(str)))]
row = policies[policies["Policy"].str.contains("Economic")].iloc[0]

render_ai_advisor(
    "Scenario Analysis",
    page_context={
        "margin_rate": margin_rate,
        "success_rate": success_rate,
        "contact_cost": contact_cost,
        "offer_cost": offer_cost,
        "horizon": horizon,
        "capacity": capacity,
        "threshold": threshold,
        "selected_contacts": int(row["Contacts"]),
        "expected_net_value": float(
            row["Expected Net Value ($)"]
        ),
        "retained_margin_per_contact": float(
            row["Retained Margin / Contact ($)"]
        ),
        "roi_pct": float(row["ROI %"]),
    },
    scored_override=econ,
    call_list_override=call_list,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Selected Contacts", f"{int(row['Contacts']):,}", f"Capacity {capacity:,}")
c2.metric("Expected Net Value", money(row["Expected Net Value ($)"]))
c3.metric("Retained Margin / Contact", money(row["Retained Margin / Contact ($)"]))
c4.metric("ROI", f"{row['ROI %']:.2f}%")

if len(selected):
    median_be = float(selected["break_even_success_rate"].replace([np.inf, -np.inf], np.nan).median())
    st.info(f"Median selected-customer break-even retention success rate: **{median_be:.1%}** under this scenario.")
else:
    st.warning("No customers are economically viable/eligible under the current scenario.")

st.subheader("Policy comparison under active assumptions")
st.dataframe(policies, use_container_width=True, hide_index=True)

st.subheader("Economic frontier")
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(econ["churn_probability"], econ["expected_net_retention_value"], alpha=0.45)
ax.axhline(0, linestyle="--")
ax.axvline(threshold, linestyle=":")
ax.set(xlabel="Predicted Churn Probability", ylabel="Expected Net Retention Value ($)", title="Risk vs Expected Economic Value")
st.pyplot(fig); plt.close(fig)

st.download_button("Download scenario call list", call_list.to_csv(index=False).encode("utf-8"), "scenario_call_list.csv", "text/csv")
