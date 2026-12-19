import streamlit as st
import pandas as pd

from src.ui_helpers import (
    load_core_outputs,
    image_if_exists,
    render_ai_advisor,
)
from src.utils import load_artifact

render_ai_advisor("Model Performance")

st.set_page_config(page_title="Model Performance | Retention DSS", layout="wide")
data = load_core_outputs()
meta, metrics = data["metadata"], data["model_metrics"]
comparison = load_artifact("outputs/tables/model_comparison.csv")
calibration = load_artifact("outputs/tables/calibration_metrics.csv")

st.title("🧠 Model Performance")
st.caption("Validation-based model selection and single final holdout evaluation")

st.warning("The 0.50 threshold below is a diagnostic classification threshold. The operational retention threshold is selected separately on validation data for business value.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
c2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
c3.metric("Brier Score", f"{metrics['brier_score']:.4f}")
c4.metric("Top-K Precision", f"{metrics['top_k_precision']:.2%}")
c5.metric("Top-K Lift", f"{metrics['top_k_lift']:.2f}×")

st.subheader("Candidate model selection — validation set only")
st.dataframe(comparison, use_container_width=True, hide_index=True)
st.caption(meta["model_selection_rule"])

st.subheader("Calibration diagnostics")
st.dataframe(calibration, use_container_width=True, hide_index=True)
image_if_exists(st, "outputs/figures/calibration_curve.png", "Quantile-binned reliability diagram; bin sample counts are annotated")

col1, col2 = st.columns(2)
with col1:
    image_if_exists(st, "outputs/figures/roc_curve.png")
    image_if_exists(st, "outputs/figures/lift_curve.png")
with col2:
    image_if_exists(st, "outputs/figures/precision_recall_curve.png")
    image_if_exists(st, "outputs/figures/confusion_matrix.png")

st.subheader("Global model-derived importance")
image_if_exists(st, "outputs/figures/global_feature_importance.png", "Permutation importance measured on the final holdout set")
