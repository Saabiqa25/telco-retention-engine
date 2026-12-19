import streamlit as st
import pandas as pd

from src.utils import load_artifact
from src.ui_helpers import render_ai_advisor

st.set_page_config(page_title="Model & Data Notes | Retention DSS", layout="wide")
st.title("📚 Model & Data Notes")
st.caption("Generated metadata, assumptions, reproducibility controls and limitations")
render_ai_advisor("Model & Data Notes")

meta = load_artifact("models/model_metadata.json")
manifest = load_artifact("outputs/manifests/run_manifest.json")
audit = load_artifact("outputs/tables/audit_summary.json")
cleaning = load_artifact("outputs/tables/cleaning_log.json")
thresholds = load_artifact("outputs/tables/threshold_analysis.csv")

for title, content in [
    ("Dataset audit", audit),
    ("Cleaning log", cleaning),
    ("Model metadata", meta),
    ("Run manifest", manifest),
]:
    with st.expander(title, expanded=(title == "Model metadata")):
        st.json(content)

st.subheader("Economic assumptions")
st.dataframe(pd.DataFrame([meta["base_assumptions"]]).T.rename(columns={0: "Baseline value"}), use_container_width=True)

st.subheader("Operating threshold analysis")
st.dataframe(thresholds, use_container_width=True, hide_index=True)

st.subheader("Key limitations")
st.markdown("""
1. Churn predictions are observational and do not estimate the causal treatment effect of a retention call or offer.
2. Expected financial value depends on scenario assumptions, especially contribution margin, retention success, offer cost and horizon.
3. The public Telco dataset is a historical benchmark, not live enterprise data; production use would require monitoring for drift and recalibration.
4. Group diagnostics are descriptive monitoring tools, not legal or causal fairness determinations.
5. The operational threshold was selected on validation data and the final test set was reserved for holdout evaluation.
""")

st.subheader("Reproduce")
st.code("python -m pip install -r requirements-lock.txt\npython run_pipeline.py\npytest -q\nstreamlit run app.py", language="bash")
