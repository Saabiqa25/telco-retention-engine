import streamlit as st
import pandas as pd

from src.ui_helpers import (
    load_core_outputs,
    money,
    image_if_exists,
    render_ai_advisor,
)


st.set_page_config(page_title="Executive Overview | Retention DSS", layout="wide")
data = load_core_outputs()
meta, metrics, policy = data["metadata"], data["model_metrics"], data["policy_metrics"]
scored, call_list = data["scored_test"], data["call_list"]
random_b = data["random_benchmark"]

render_ai_advisor("Executive Overview")

st.title("📈 Executive Overview")
st.caption("Management view of model quality, retention capacity and expected decision value")

cols = st.columns(6)
cols[0].metric("Evaluated Customers", f"{len(scored):,}")
cols[1].metric("Contacts Selected", f"{policy['customers_contacted']:,}", f"{policy['capacity_utilization_pct']:.0f}% capacity")
cols[2].metric("Churners Captured", f"{policy['actual_churners_captured']:,}")
cols[3].metric("Retained Margin / Contact", money(policy["retained_margin_per_contact"]))
cols[4].metric("Expected Net Value", money(policy["expected_net_retention_value"]))
cols[5].metric("ROI", f"{policy['roi_pct']:.2f}%")

st.subheader("Why this is a decision-support system")
st.markdown(
    f"The model's test ROC-AUC is **{metrics['roc_auc']:.4f}**, but model accuracy is not the operating objective. "
    f"The decision engine uses the validation-selected threshold **{policy['operating_threshold']:.2f}**, "
    f"economic viability and a hard capacity of **{policy['capacity_limit']:,}** contacts to produce the weekly queue."
)

r = random_b["metrics"]["Expected Net Value ($)"]
st.info(
    f"Random outreach benchmark ({random_b['n_simulations']:,} simulations): mean {money(r['mean'])}; "
    f"95% simulation interval {money(r['p2_5'])} to {money(r['p97_5'])}."
)

left, right = st.columns(2)
with left:
    image_if_exists(st, "outputs/figures/policy_comparison.png", "Expected net value across retention policies")
with right:
    image_if_exists(st, "outputs/figures/random_policy_benchmark.png", "Operational policy versus random outreach")

st.subheader("Top 10 outreach priorities")
display = call_list.head(10).copy()
st.dataframe(display, use_container_width=True, hide_index=True)
