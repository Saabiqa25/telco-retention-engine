"""Shared Streamlit loading/formatting helpers."""
from pathlib import Path
import pandas as pd

from src.utils import load_artifact


def load_core_outputs():
    return {
        "metadata": load_artifact("models/model_metadata.json"),
        "manifest": load_artifact("outputs/manifests/run_manifest.json"),
        "model_metrics": load_artifact("outputs/metrics/model_metrics.json"),
        "policy_metrics": load_artifact("outputs/metrics/policy_metrics.json"),
        "random_benchmark": load_artifact("outputs/metrics/random_policy_benchmark.json"),
        "policy_comparison": load_artifact("outputs/tables/policy_comparison.csv"),
        "scored_test": load_artifact("outputs/predictions/scored_test_customers.csv"),
        "call_list": load_artifact("outputs/call_lists/weekly_retention_call_list.csv"),
    }


def money(value) -> str:
    return f"${float(value):,.2f}"


def pct(value, already_pct: bool = False) -> str:
    v = float(value)
    return f"{v:.2f}%" if already_pct else f"{v:.2%}"


def image_if_exists(st, path: str, caption: str | None = None):
    if Path(path).exists():
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"Figure not available: {path}. Run `python run_pipeline.py`.")

def render_ai_advisor(
    current_page: str,
    *,
    page_context=None,
    scored_override=None,
    call_list_override=None,
    selected_customer_id: str | None = None,
):
    """Render the zero-cost grounded advisor in the Streamlit sidebar."""
    import streamlit as st
    from src.advisor import answer_question

    history_key = "dss_advisor_history"
    input_key = f"dss_advisor_input_{current_page.replace(' ', '_')}"

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    with st.sidebar:
        st.divider()
        st.subheader("🤖 Insights Assistant")
        st.caption(
            "Grounded in this DSS only — no external API or paid service."
        )

        c1, c2 = st.columns(2)
        quick_question = None

        if c1.button(
            "Explain this page",
            key=f"advisor_page_{current_page}",
            use_container_width=True,
        ):
            quick_question = "Explain this page"

        if c2.button(
            "Current results",
            key=f"advisor_results_{current_page}",
            use_container_width=True,
        ):
            quick_question = (
                "What is the current expected net value and ROI?"
            )

        if selected_customer_id:
            if st.button(
                "Explain selected customer",
                key=f"advisor_customer_{current_page}",
                use_container_width=True,
            ):
                quick_question = (
                    f"Why was customer {selected_customer_id} "
                    "selected or not selected? "
                    "Explain the main risk factors."
                )

        with st.form(
            key=f"advisor_form_{current_page}",
            clear_on_submit=True,
        ):
            question = st.text_input(
                "Ask about the system or a customer ID",
                key=input_key,
                placeholder=(
                    "e.g. Why was customer 1400-MMYXY selected?"
                ),
            )

            submitted = st.form_submit_button(
                "Ask",
                use_container_width=True,
            )

        user_question = (
            quick_question
            if quick_question
            else (question if submitted else None)
        )

        if user_question:
            reply = answer_question(
                user_question,
                current_page,
                page_context=page_context,
                scored_override=scored_override,
                call_list_override=call_list_override,
            )

            st.session_state[history_key].append(
                {
                    "page": current_page,
                    "question": user_question,
                    "answer": reply,
                }
            )

            st.session_state[history_key] = (
                st.session_state[history_key][-8:]
            )

        history = st.session_state[history_key]

        if history:
            with st.expander(
                "Advisor conversation",
                expanded=True,
            ):
                for item in history[-4:]:
                    st.markdown(
                        f"**You:** {item['question']}"
                    )
                    st.markdown(
                        f"**Advisor:** {item['answer']}"
                    )
        else:
            st.info(
                'Try: “Explain this page”, '
                '“What does lift mean?”, '
                "or enter a customer ID."
            )

        if st.button(
            "Clear advisor history",
            key=f"advisor_clear_{current_page}",
            use_container_width=True,
        ):
            st.session_state[history_key] = []
            st.rerun()