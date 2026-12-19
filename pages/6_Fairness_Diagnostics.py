import streamlit as st

from src.ui_helpers import render_ai_advisor
from src.utils import load_artifact
    
st.set_page_config(page_title="Fairness Diagnostics | Retention DSS", layout="wide")
st.title("⚖️ Fairness / Group Performance Diagnostic")
st.caption("Monitoring differences across groups; this page does not claim legal fairness or causal discrimination")

render_ai_advisor("Fairness Diagnostics")

fairness = load_artifact("outputs/tables/fairness_analysis.csv")
st.dataframe(fairness, use_container_width=True, hide_index=True)

st.markdown("""
Interpretation guidance:
- **Selection rate** measures how often a group enters the operational retention queue.
- **Precision/recall/FPR** use the diagnostic model threshold, not the economic intervention policy.
- Differences can arise from feature distributions, churn prevalence, model error or the economic ranking rule.
- These descriptive diagnostics should trigger investigation; they are not proof of fairness or unfairness by themselves.
""")
