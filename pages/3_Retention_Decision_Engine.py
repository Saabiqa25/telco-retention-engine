import streamlit as st

from src.ui_helpers import (
    load_core_outputs,
    money,
    image_if_exists,
    render_ai_advisor,
)

st.set_page_config(page_title="Retention Decision Engine | Retention DSS", layout="wide")
data = load_core_outputs()
policy_df, call_list, policy = data["policy_comparison"], data["call_list"], data["policy_metrics"]

render_ai_advisor("Retention Decision Engine")

st.title("🎯 Retention Decision Engine")
st.caption("From predicted churn risk to a capacity-constrained outreach queue")

st.subheader("Policy comparison")
st.dataframe(policy_df, use_container_width=True, hide_index=True)
image_if_exists(st, "outputs/figures/policy_comparison.png")

st.subheader("Frozen operational policy")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Operating Threshold", f"{policy['operating_threshold']:.2f}")
c2.metric("Contacts", f"{policy['customers_contacted']:,}/{policy['capacity_limit']:,}")
c3.metric("Expected Net Value", money(policy["expected_net_retention_value"]))
c4.metric("Net Value / Contact", money(policy["net_value_per_contact"]))

st.markdown("Customers must pass the validation-selected probability threshold, have positive expected net retention value, and then compete for limited capacity based on expected net value.")

st.subheader("Weekly retention call list")
st.dataframe(call_list, use_container_width=True, hide_index=True)
st.download_button(
    "Download weekly call list (CSV)",
    data=call_list.to_csv(index=False).encode("utf-8"),
    file_name="weekly_retention_call_list.csv",
    mime="text/csv",
)
