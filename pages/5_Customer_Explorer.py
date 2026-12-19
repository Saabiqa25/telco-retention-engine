import streamlit as st
import pandas as pd

from src.ui_helpers import (
    load_core_outputs,
    money,
    render_ai_advisor,
)
from src.utils import load_artifact
from src.explainability import explain_customer_prediction

st.set_page_config(page_title="Customer Explorer | Retention DSS", layout="wide")
data = load_core_outputs()
scored = data["scored_test"]
call_list = data["call_list"]
model = load_artifact("models/final_pipeline.joblib")
reference = load_artifact("outputs/manifests/explainability_reference_profile.json")

st.title("🔎 Customer Explorer")
st.caption("Exact-customer prediction, economics and model-derived perturbation explanation")

scope = st.radio("Customer set", ["Operational call list", "All test customers"], horizontal=True)
source = call_list if scope == "Operational call list" else scored
customer_id = st.selectbox("Customer ID", source["customerID"].astype(str).tolist())
match = scored[scored["customerID"].astype(str) == str(customer_id)]
if match.empty:
    st.error("Customer not found. No fallback customer will be displayed.")
    st.stop()
row = match.iloc[0]

render_ai_advisor(
    "Customer Explorer",
    selected_customer_id=str(customer_id),
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Churn Probability", f"{row['churn_probability']:.1%}")
c2.metric("Margin at Risk", money(row["margin_at_risk"]))
c3.metric("Expected Retained Margin", money(row["expected_retained_margin"]))
c4.metric("Expected Net Value", money(row["expected_net_retention_value"]))
c5.metric("Economically Viable", "Yes" if bool(row["is_economically_viable"]) else "No")

raw_be = float(row["raw_break_even_probability"])
if raw_be > 1:
    st.warning("This customer's break-even churn probability exceeds 100%; under the baseline assumptions the intervention is not economically viable even if churn were certain.")
else:
    st.info(f"Break-even churn probability: {raw_be:.1%}. Break-even retention success rate: {float(row['break_even_success_rate']):.1%}.")

expl = explain_customer_prediction(model, row, reference, top_n=5)
st.subheader("Model-derived local explanation")
st.caption(expl["method"] + ". " + expl["disclaimer"])

left, right = st.columns(2)
with left:
    st.markdown("**Risk-increasing features**")
    risk = pd.DataFrame(expl["risk_increasing_features"])
    st.dataframe(risk[["display_feature", "customer_value", "reference_value", "probability_contribution"]] if not risk.empty else risk, use_container_width=True, hide_index=True)
with right:
    st.markdown("**Risk-reducing features**")
    protective = pd.DataFrame(expl["risk_reducing_features"])
    st.dataframe(protective[["display_feature", "customer_value", "reference_value", "probability_contribution"]] if not protective.empty else protective, use_container_width=True, hide_index=True)

with st.expander("Customer record"):
    st.dataframe(pd.DataFrame([row]), use_container_width=True, hide_index=True)
