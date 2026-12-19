import streamlit as st
import pandas as pd

from src.config import RetentionEconomicsConfig
from src.data_validation import validate_operational_cohort
from src.decision_engine import score_new_cohort
from src.evaluation import evaluate_predictions
from src.preprocessing import prepare_xy
from src.ui_helpers import money, render_ai_advisor
from src.utils import load_artifact

st.set_page_config(page_title="Score New Cohort | Retention DSS", layout="wide")
st.title("📤 Score New Customer Cohort")
st.caption("Upload an unlabeled customer CSV, score churn risk, apply retention economics, and generate a capacity-constrained call list")

model = load_artifact("models/final_pipeline.joblib")
metadata = load_artifact("models/model_metadata.json")
base = metadata["base_assumptions"]

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded is None:
    render_ai_advisor("Score New Cohort")

    st.info(
        "The CSV must include customerID plus the "
        "model feature columns. A Churn column is optional."
    )
    st.stop()

try:
    incoming = pd.read_csv(uploaded)
    cohort, warnings = validate_operational_cohort(incoming)
except Exception as exc:
    st.error(f"The uploaded cohort is not valid: {exc}")
    st.stop()

for w in warnings:
    st.warning(w)

capacity_default = min(int(base["weekly_contact_capacity"]), len(cohort))
capacity = st.number_input("Contact capacity", min_value=0, max_value=len(cohort), value=capacity_default, step=1)
threshold = st.slider("Minimum churn probability", 0.0, 0.95, float(metadata["operating_threshold"]), 0.01)

cfg = RetentionEconomicsConfig(
    contribution_margin_rate=float(base["contribution_margin_rate"]),
    retention_success_rate=float(base["retention_success_rate"]),
    contact_cost=float(base["contact_cost"]),
    retention_offer_cost=float(base["retention_offer_cost"]),
    margin_horizon_months=int(base["margin_horizon_months"]),
    weekly_contact_capacity=int(capacity),
    weekly_retention_budget=base.get("weekly_retention_budget"),
    offer_cost_mode=base.get("offer_cost_mode", "conservative"),
    offer_redemption_probability=float(base.get("offer_redemption_probability", 1.0)),
)

try:
    scored, call_list = score_new_cohort(model, cohort, cfg, minimum_probability=threshold)
except Exception as exc:
    st.error(f"Scoring failed: {exc}")
    st.stop()

render_ai_advisor(
    "Score New Cohort",
    page_context={
        "capacity": int(capacity),
        "threshold": float(threshold),
        "selected_contacts": len(call_list),
        "expected_net_value": float(
            call_list[
                "expected_net_retention_value"
            ].sum()
        ) if len(call_list) else 0.0,
    },
    scored_override=scored,
    call_list_override=call_list,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Uploaded Customers", f"{len(cohort):,}")
c2.metric("Contacts Selected", f"{len(call_list):,}")
c3.metric("Total Expected Net Value", money(call_list["expected_net_retention_value"].sum() if len(call_list) else 0))
c4.metric("Mean Churn Probability", f"{scored['churn_probability'].mean():.1%}")

if "Churn_Binary" in cohort.columns:
    X, y, _ = prepare_xy(cohort)
    probs = model.predict_proba(X)[:, 1]
    live_metrics = evaluate_predictions(y, probs, threshold=0.50, top_k=min(capacity, len(cohort)))
    with st.expander("Evaluation metrics because labels were supplied"):
        st.json(live_metrics)

st.subheader("Generated call list")
st.dataframe(call_list, use_container_width=True, hide_index=True)
st.download_button("Download call list", call_list.to_csv(index=False).encode("utf-8"), "new_cohort_retention_call_list.csv", "text/csv")
st.download_button("Download scored cohort", scored.to_csv(index=False).encode("utf-8"), "scored_customer_cohort.csv", "text/csv")
