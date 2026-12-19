"""End-to-end reproducible pipeline for the Streamlit Customer Retention DSS.

Governance: model/policy selection uses TRAIN + VALIDATION only. TEST is used once
for final evaluation after the model family, calibration choice, and operating threshold
have been frozen.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

from src.calibration import assess_calibration, fit_calibrated_model
from src.config import (
    RAW_DATA_PATH, PROCESSED_DATA_PATH, FINAL_MODEL_PATH, MODEL_METADATA_PATH,
    RUN_MANIFEST_PATH, RANDOM_SEED, TEST_SIZE, VALIDATION_SIZE,
    BASELINE_DIAGNOSTIC_THRESHOLD, CALIBRATION_METHOD,
    RANDOM_POLICY_SIMULATIONS, RetentionEconomicsConfig,
)
from src.data_validation import audit_dataset, clean_and_validate
from src.decision_engine import (
    compare_all_policies, generate_retention_call_list, threshold_analysis,
    select_operating_threshold, capacity_analysis, random_policy_benchmark,
    apply_retention_policy,
)
from src.economics import calculate_customer_economics, summarize_campaign_economics
from src.evaluation import evaluate_predictions, compute_lift_table
from src.explainability import (
    compute_global_permutation_importance, build_reference_profile,
    explain_customer_prediction,
)
from src.fairness import fairness_diagnostics
from src.modeling import get_candidate_models, build_model_pipeline
from src.preprocessing import stratified_train_val_test_split, prepare_xy
from src.utils import save_artifact, sha256_file, environment_versions


def ensure_output_dirs() -> None:
    for p in [
        "outputs/metrics", "outputs/tables", "outputs/figures", "outputs/call_lists",
        "outputs/predictions", "outputs/manifests", "models", "data/processed",
    ]:
        Path(p).mkdir(parents=True, exist_ok=True)


def save_target_distribution(cleaned_df: pd.DataFrame) -> None:
    counts = cleaned_df["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values)
    ax.set_title("Churn Target Distribution")
    ax.set_xlabel("Churn Status")
    ax.set_ylabel("Customer Count")
    for i, value in enumerate(counts.values):
        ax.text(i, value, f"{int(value):,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig("outputs/figures/target_distribution.png", dpi=180)
    plt.close(fig)


def save_evaluation_figures(y_test, test_probs, metrics, lift_df, selected_calibration):
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC AUC = {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve — Final Test Set")
    ax.legend()
    fig.tight_layout(); fig.savefig("outputs/figures/roc_curve.png", dpi=180); plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_test, test_probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"PR AUC = {metrics['pr_auc']:.3f}")
    ax.axhline(float(np.mean(y_test)), linestyle="--", label=f"Base rate = {np.mean(y_test):.1%}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–Recall Curve — Final Test Set")
    ax.legend()
    fig.tight_layout(); fig.savefig("outputs/figures/precision_recall_curve.png", dpi=180); plt.close(fig)

    cm = confusion_matrix(y_test, (test_probs >= BASELINE_DIAGNOSTIC_THRESHOLD).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm)
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, str(val), ha="center", va="center")
    ax.set_xticks([0, 1], labels=["Retained", "Churned"])
    ax.set_yticks([0, 1], labels=["Retained", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — Diagnostic Threshold {BASELINE_DIAGNOSTIC_THRESHOLD:.2f}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig("outputs/figures/confusion_matrix.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(lift_df["decile"], lift_df["cum_lift"], marker="o", label="Cumulative lift")
    ax.axhline(1.0, linestyle="--", label="Random baseline")
    ax.set(xlabel="Decile", ylabel="Lift", title="Cumulative Lift — Final Test Set")
    ax.legend(); fig.tight_layout(); fig.savefig("outputs/figures/lift_curve.png", dpi=180); plt.close(fig)

    uncal = pd.DataFrame(selected_calibration["uncalibrated"]["table"])
    cal = pd.DataFrame(selected_calibration["calibrated"]["table"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    if not uncal.empty:
        ax.plot(uncal["mean_predicted_probability"], uncal["empirical_churn_rate"], marker="o", label="Uncalibrated validation")
    if not cal.empty:
        ax.plot(cal["mean_predicted_probability"], cal["empirical_churn_rate"], marker="s", label="Calibrated validation")
        for _, row in cal.iterrows():
            ax.annotate(f"n={int(row['count'])}", (row["mean_predicted_probability"], row["empirical_churn_rate"]), fontsize=7)
    ax.set(xlabel="Mean Predicted Probability", ylabel="Empirical Churn Rate", title="Reliability Diagram — Quantile Bins")
    ax.legend(); fig.tight_layout(); fig.savefig("outputs/figures/calibration_curve.png", dpi=180); plt.close(fig)


def run() -> None:
    started = dt.datetime.now(dt.timezone.utc)
    print("=" * 72)
    print("CUSTOMER CHURN & RETENTION DSS — STREAMLIT PIPELINE")
    print("=" * 72)
    ensure_output_dirs()

    # 1. Data audit and domain-safe cleaning
    raw_df = pd.read_csv(RAW_DATA_PATH)
    raw_hash = sha256_file(RAW_DATA_PATH)
    audit = audit_dataset(raw_df)
    save_artifact(audit, "outputs/tables/audit_summary.json")
    if audit["missing_required_columns"]:
        raise ValueError(f"Raw dataset is missing columns: {audit['missing_required_columns']}")

    cleaned_df, cleaning_log = clean_and_validate(raw_df)
    save_artifact(cleaned_df, PROCESSED_DATA_PATH)
    save_artifact(cleaning_log, "outputs/tables/cleaning_log.json")
    save_target_distribution(cleaned_df)

    # 2. Governance split
    splits = stratified_train_val_test_split(cleaned_df, TEST_SIZE, VALIDATION_SIZE, RANDOM_SEED)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    for name, frame in splits.items():
        save_artifact(frame[["customerID", "Churn_Binary"]], f"outputs/manifests/{name}_split_ids.csv")
    X_train, y_train, _ = prepare_xy(train_df)
    X_val, y_val, _ = prepare_xy(val_df)
    X_test, y_test, _ = prepare_xy(test_df)

    base_config = RetentionEconomicsConfig()

    # 3. Candidate comparison on validation only, including calibration and business value
    candidate_rows = []
    candidate_state = {}
    for model_name, classifier in get_candidate_models().items():
        print(f"Training candidate: {model_name}")
        base_model = build_model_pipeline(classifier)
        base_model.fit(X_train, y_train)
        uncal_probs = base_model.predict_proba(X_val)[:, 1]
        uncal_calib = assess_calibration(y_val, uncal_probs)

        calibrated_model = fit_calibrated_model(build_model_pipeline(get_candidate_models()[model_name]), X_train, y_train, method=CALIBRATION_METHOD)
        cal_probs = calibrated_model.predict_proba(X_val)[:, 1]
        cal_calib = assess_calibration(y_val, cal_probs)

        if cal_calib["brier_score"] <= uncal_calib["brier_score"]:
            chosen_model, chosen_probs, chosen_calib, is_calibrated = calibrated_model, cal_probs, cal_calib, True
        else:
            chosen_model, chosen_probs, chosen_calib, is_calibrated = base_model, uncal_probs, uncal_calib, False

        pred_metrics = evaluate_predictions(y_val, chosen_probs, BASELINE_DIAGNOSTIC_THRESHOLD, base_config.weekly_contact_capacity)
        t_analysis = threshold_analysis(val_df, chosen_probs, base_config)
        op_threshold = select_operating_threshold(t_analysis)
        op_eval = apply_retention_policy(val_df, "economic_ranking", base_config, chosen_probs, minimum_probability=op_threshold)
        op_selected = op_eval[op_eval["is_selected"]]
        op_summary = summarize_campaign_economics(op_selected, base_config, len(val_df))
        total_churners = int(val_df["Churn_Binary"].sum())
        precision_at_capacity = float(op_selected["Churn_Binary"].mean()) if len(op_selected) else 0.0
        recall_at_capacity = float(op_selected["Churn_Binary"].sum() / total_churners) if total_churners else 0.0

        candidate_rows.append({
            "model_name": model_name,
            "calibrated": is_calibrated,
            "calibration_method": CALIBRATION_METHOD if is_calibrated else "none",
            "roc_auc": pred_metrics["roc_auc"], "pr_auc": pred_metrics["pr_auc"],
            "brier_score": pred_metrics["brier_score"], "ece": chosen_calib["ece"],
            "diagnostic_precision": pred_metrics["precision"], "diagnostic_recall": pred_metrics["recall"],
            "diagnostic_f1": pred_metrics["f1"],
            "selected_operating_threshold": op_threshold,
            "contacts_at_operating_point": op_summary["customers_contacted"],
            "precision_at_operating_point": round(precision_at_capacity, 4),
            "recall_at_operating_point": round(recall_at_capacity, 4),
            "expected_net_value_validation": op_summary["expected_net_retention_value"],
            "retained_margin_per_contact_validation": op_summary["retained_margin_per_contact"],
            "roi_validation_pct": op_summary["roi_pct"],
        })
        candidate_state[model_name] = {
            "model": chosen_model, "validation_probs": chosen_probs,
            "uncalibrated_calibration": uncal_calib, "calibrated_calibration": cal_calib,
            "selected_calibration": chosen_calib, "is_calibrated": is_calibrated,
            "operating_threshold": op_threshold, "threshold_analysis": t_analysis,
        }

    comparison_df = pd.DataFrame(candidate_rows).sort_values(
        ["expected_net_value_validation", "brier_score", "pr_auc"], ascending=[False, True, False]
    ).reset_index(drop=True)
    comparison_df["selection_rank"] = np.arange(1, len(comparison_df) + 1)
    save_artifact(comparison_df, "outputs/tables/model_comparison.csv")

    selected_name = str(comparison_df.iloc[0]["model_name"])
    selected_state = candidate_state[selected_name]
    selected_threshold = float(selected_state["operating_threshold"])
    save_artifact(selected_state["threshold_analysis"], "outputs/tables/threshold_analysis.csv")

    calibration_payload = {
        "model_name": selected_name,
        "selected_is_calibrated": selected_state["is_calibrated"],
        "uncalibrated": selected_state["uncalibrated_calibration"],
        "calibrated": selected_state["calibrated_calibration"],
    }
    save_artifact(calibration_payload, "outputs/metrics/calibration_metrics.json")
    save_artifact(pd.DataFrame([
        {"Pipeline": f"{selected_name} (Uncalibrated)", "Brier Score": calibration_payload["uncalibrated"]["brier_score"], "ECE": calibration_payload["uncalibrated"]["ece"]},
        {"Pipeline": f"{selected_name} (Calibrated {CALIBRATION_METHOD})", "Brier Score": calibration_payload["calibrated"]["brier_score"], "ECE": calibration_payload["calibrated"]["ece"]},
    ]), "outputs/tables/calibration_metrics.csv")

    # 4. Freeze the exact model fitted on TRAIN and selected on VALIDATION, then evaluate TEST once.
    # We deliberately do not refit on validation before the holdout test because doing so would
    # change the probability mapping after the operating threshold was selected.
    final_model = selected_state["model"]
    test_probs = final_model.predict_proba(X_test)[:, 1]
    final_metrics = evaluate_predictions(y_test, test_probs, BASELINE_DIAGNOSTIC_THRESHOLD, base_config.weekly_contact_capacity)
    save_artifact(final_metrics, "outputs/metrics/model_metrics.json")
    save_artifact(pd.DataFrame([final_metrics]), "outputs/tables/final_test_metrics.csv")
    test_lift = compute_lift_table(y_test.to_numpy(), test_probs)
    save_artifact(test_lift, "outputs/tables/test_lift_table.csv")
    save_evaluation_figures(y_test.to_numpy(), test_probs, final_metrics, test_lift, calibration_payload)

    # 5. Final business-policy evaluation and frozen operational call list
    policy_df = compare_all_policies(test_df, test_probs, base_config, minimum_probability=0.0)
    save_artifact(policy_df, "outputs/tables/policy_comparison.csv")

    operational_eval = apply_retention_policy(test_df, "economic_ranking", base_config, test_probs, minimum_probability=selected_threshold)
    operational_selected = operational_eval[operational_eval["is_selected"]]
    operational_summary = summarize_campaign_economics(operational_selected, base_config, len(test_df))
    operational_summary.update({
        "operating_threshold": selected_threshold,
        "policy": "economic_ranking",
        "threshold_selected_on": "validation",
    })
    save_artifact(operational_summary, "outputs/metrics/policy_metrics.json")

    call_list = generate_retention_call_list(test_df, test_probs, base_config, minimum_probability=selected_threshold)
    save_artifact(call_list, "outputs/call_lists/weekly_retention_call_list.csv")

    scored_test = calculate_customer_economics(test_df, test_probs, base_config)
    scored_test["is_selected_operational"] = scored_test["customerID"].astype(str).isin(set(call_list["customerID"].astype(str)))
    save_artifact(scored_test, "outputs/predictions/scored_test_customers.csv")

    # 6. Decision sensitivity artifacts
    random_benchmark = random_policy_benchmark(test_df, test_probs, base_config, n_simulations=RANDOM_POLICY_SIMULATIONS)
    save_artifact(random_benchmark, "outputs/metrics/random_policy_benchmark.json")
    cap_df = capacity_analysis(test_df, test_probs, base_config, minimum_probability=selected_threshold)
    save_artifact(cap_df, "outputs/tables/capacity_analysis.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(cap_df["Capacity"], cap_df["Expected Net Value ($)"], marker="o")
    ax.set(xlabel="Weekly Contact Capacity", ylabel="Expected Net Value ($)", title="Expected Net Value vs Contact Capacity")
    fig.tight_layout(); fig.savefig("outputs/figures/net_value_vs_capacity.png", dpi=180); plt.close(fig)

    threshold_df = selected_state["threshold_analysis"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_df["Threshold"], threshold_df["Expected Net Value ($)"], marker="o")
    ax.axvline(selected_threshold, linestyle="--", label=f"Selected = {selected_threshold:.2f}")
    ax.set(xlabel="Minimum Churn Probability", ylabel="Expected Net Value ($)", title="Validation Net Value vs Operating Threshold")
    ax.legend(); fig.tight_layout(); fig.savefig("outputs/figures/net_value_vs_threshold.png", dpi=180); plt.close(fig)

    policy_plot = policy_df[policy_df["Contacts"] > 0].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(policy_plot["Policy"], policy_plot["Expected Net Value ($)"])
    ax.set(xlabel="Expected Net Value ($)", title="Retention Policy Comparison")
    fig.tight_layout(); fig.savefig("outputs/figures/policy_comparison.png", dpi=180); plt.close(fig)

    # Random benchmark comparison
    random_mean = random_benchmark["metrics"]["Expected Net Value ($)"]["mean"]
    random_lo = random_benchmark["metrics"]["Expected Net Value ($)"]["p2_5"]
    random_hi = random_benchmark["metrics"]["Expected Net Value ($)"]["p97_5"]
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [random_mean, operational_summary["expected_net_retention_value"]]
    ax.bar(["Random mean", "Operational policy"], vals)
    ax.errorbar([0], [random_mean], yerr=[[random_mean-random_lo], [random_hi-random_mean]], fmt="none", capsize=5)
    ax.set_ylabel("Expected Net Value ($)")
    ax.set_title("Operational Policy vs 1,000 Random Outreach Simulations")
    fig.tight_layout(); fig.savefig("outputs/figures/random_policy_benchmark.png", dpi=180); plt.close(fig)

    # 7. Model-derived explainability
    global_imp = compute_global_permutation_importance(final_model, X_test, y_test, n_repeats=10)
    save_artifact(global_imp, "outputs/tables/global_feature_importance.csv")
    top = global_imp.head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["display_feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set(xlabel="Decrease in ROC-AUC after permutation", title="Global Permutation Importance")
    fig.tight_layout(); fig.savefig("outputs/figures/global_feature_importance.png", dpi=180); plt.close(fig)

    reference_profile = build_reference_profile(train_df)
    explanations = []
    for customer_id in call_list.head(10)["customerID"].tolist():
        row = test_df[test_df["customerID"] == customer_id].iloc[0]
        explanations.append(explain_customer_prediction(final_model, row, reference_profile, top_n=5))
    save_artifact(explanations, "outputs/tables/customer_explanations_sample.json")
    save_artifact(reference_profile, "outputs/manifests/explainability_reference_profile.json")

    # 8. Fairness/group performance diagnostic
    fairness_df = fairness_diagnostics(scored_test, set(call_list["customerID"].astype(str)), BASELINE_DIAGNOSTIC_THRESHOLD)
    save_artifact(fairness_df, "outputs/tables/fairness_analysis.csv")

    # 9. Persist model, metadata, authoritative manifests
    save_artifact(final_model, FINAL_MODEL_PATH)
    env = environment_versions()
    metadata = {
        "model_name": selected_name,
        "is_calibrated": bool(selected_state["is_calibrated"]),
        "calibration_method": CALIBRATION_METHOD if selected_state["is_calibrated"] else "none",
        "training_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "dataset_sha256": raw_hash,
        "training_records": int(len(train_df)),
        "validation_records": int(len(val_df)),
        "test_records": int(len(test_df)),
        "diagnostic_threshold": BASELINE_DIAGNOSTIC_THRESHOLD,
        "operating_threshold": selected_threshold,
        "model_selection_rule": "Max validation expected net value; tie-break lower Brier score; second tie-break higher PR-AUC",
        "evaluation_metrics": final_metrics,
        "base_assumptions": base_config.__dict__,
        "environment_versions": env,
    }
    save_artifact(metadata, MODEL_METADATA_PATH)

    finished = dt.datetime.now(dt.timezone.utc)
    manifest = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "started_utc": started.isoformat(), "finished_utc": finished.isoformat(),
        "raw_dataset_sha256": raw_hash,
        "raw_rows": int(len(raw_df)), "usable_rows": int(len(cleaned_df)),
        "train_rows": int(len(train_df)), "validation_rows": int(len(val_df)), "test_rows": int(len(test_df)),
        "random_seed": RANDOM_SEED,
        "selected_model": selected_name,
        "is_calibrated": bool(selected_state["is_calibrated"]),
        "model_selection_rule": metadata["model_selection_rule"],
        "operating_policy": "economic_ranking",
        "operating_threshold": selected_threshold,
        "capacity": base_config.weekly_contact_capacity,
        "environment_versions": env,
        "final_model_metrics": final_metrics,
        "final_business_metrics": operational_summary,
        "artifacts": {
            "model": FINAL_MODEL_PATH,
            "metadata": MODEL_METADATA_PATH,
            "call_list": "outputs/call_lists/weekly_retention_call_list.csv",
            "scored_test": "outputs/predictions/scored_test_customers.csv",
            "model_comparison": "outputs/tables/model_comparison.csv",
            "threshold_analysis": "outputs/tables/threshold_analysis.csv",
            "fairness": "outputs/tables/fairness_analysis.csv",
        },
    }
    save_artifact(manifest, RUN_MANIFEST_PATH)

    print("\nPIPELINE COMPLETED SUCCESSFULLY")
    print(f"Selected model: {selected_name}")
    print(f"Operating threshold: {selected_threshold:.2f}")
    print(f"Test ROC-AUC: {final_metrics['roc_auc']:.4f}")
    print(f"Operational contacts: {operational_summary['customers_contacted']}")
    print(f"Expected net value: ${operational_summary['expected_net_retention_value']:,.2f}")


if __name__ == "__main__":
    run()
