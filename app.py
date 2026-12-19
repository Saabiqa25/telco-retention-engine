"""Streamlit entry point for the authoritative Python Customer Retention DSS."""
import streamlit as st

from src.ui_helpers import (
    load_core_outputs,
    money,
    render_ai_advisor,
)

render_ai_advisor("Home")

st.set_page_config(page_title="Customer Retention Decision Support System", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.small-note {color:#64748B; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

try:
    data = load_core_outputs()
except Exception as exc:
    st.error(f"System artifacts could not be loaded: {exc}")
    st.info("Run `python run_pipeline.py` first, then relaunch Streamlit.")
    st.stop()

meta = data["metadata"]
policy = data["policy_metrics"]
metrics = data["model_metrics"]
random_b = data["random_benchmark"]

with st.sidebar:
    st.title("🎯 Retention DSS")
    st.caption("BAA5123 AI & Decision Making — Streamlit implementation")
    st.markdown(f"**Final model:** {meta['model_name']}")
    st.markdown(f"**Calibrated:** {meta['is_calibrated']}")
    st.markdown(f"**Operating threshold:** {meta['operating_threshold']:.2f}")
    st.markdown(f"**Weekly capacity:** {policy['capacity_limit']:,}")
    st.info("All displayed analytical KPIs are loaded from machine-generated pipeline artifacts.")

st.title("Customer Churn & Retention Decision Support System")
st.caption("From calibrated churn risk to capacity-constrained retention action and expected business value")

st.markdown("""
This application supports a retention manager who cannot contact every customer. It combines churn probability,
customer contribution margin, intervention cost, retention effectiveness, and team capacity to determine who should
be contacted first. Prediction is therefore treated as an input to a business decision—not the final outcome.
""")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Final Test Customers", f"{metrics['top_k'] if False else meta['test_records']:,}")
c2.metric("Weekly Contacts", f"{policy['customers_contacted']:,}", f"Capacity {policy['capacity_limit']:,}")
c3.metric("Retained Margin / Contact", money(policy["retained_margin_per_contact"]))
c4.metric("Expected Net Value", money(policy["expected_net_retention_value"]))
c5.metric("ROI", f"{policy['roi_pct']:.2f}%")

st.subheader("Operational decision")
st.write(
    f"The frozen policy uses a minimum churn probability of **{policy['operating_threshold']:.2f}**, then ranks "
    f"economically viable customers by expected net retention value and selects at most **{policy['capacity_limit']:,}** contacts."
)

rand = random_b["metrics"]["Expected Net Value ($)"]
st.success(
    f"Operational expected net value: {money(policy['expected_net_retention_value'])}. "
    f"Across {random_b['n_simulations']:,} random outreach simulations, mean expected net value was {money(rand['mean'])} "
    f"(95% simulation interval {money(rand['p2_5'])} to {money(rand['p97_5'])})."
)

st.subheader("Use the pages in the sidebar")
st.markdown("""
- **Executive Overview** — management KPIs and decision value.
- **Model Performance** — predictive, calibration, lift and model-selection evidence.
- **Retention Decision Engine** — policy comparison and weekly call list.
- **Scenario Analysis** — change economics and capacity using the central Python engine.
- **Customer Explorer** — exact-customer economics and model-derived local explanation.
- **Fairness Diagnostics** — group performance monitoring without unsupported fairness claims.
- **Score New Cohort** — upload an unlabeled customer CSV and generate an operational call list.
- **Model & Data Notes** — assumptions, environment, reproducibility and limitations.
""")
