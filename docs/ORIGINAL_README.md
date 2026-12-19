# Customer Churn & Retention Decision Support System

Authoritative **Python + Streamlit** implementation for the BAA5123 AI and Decision Making customer-churn / retention-allocation project.

## Purpose

The system does not stop at predicting churn. It converts calibrated churn probabilities into an operational retention decision under explicit economics and a fixed contact-capacity constraint:

`raw data → leakage-safe preprocessing → model development → probability calibration → validation-based operating threshold → customer economics → capacity-constrained ranking → weekly call list`

## Source of truth

All analytical numbers shown by Streamlit are loaded from machine-generated artifacts produced by `run_pipeline.py`. The UI does not contain manually typed model or policy results.

Key authoritative artifacts:

- `models/final_pipeline.joblib`
- `models/model_metadata.json`
- `outputs/manifests/run_manifest.json`
- `outputs/metrics/model_metrics.json`
- `outputs/metrics/policy_metrics.json`
- `outputs/metrics/calibration_metrics.json`
- `outputs/metrics/random_policy_benchmark.json`
- `outputs/tables/model_comparison.csv`
- `outputs/tables/threshold_analysis.csv`
- `outputs/tables/policy_comparison.csv`
- `outputs/tables/fairness_analysis.csv`
- `outputs/call_lists/weekly_retention_call_list.csv`

## Architecture

```text
Telco CSV
  ↓
Domain-safe validation/cleaning
  ↓
60/20/20 stratified train/validation/test split
  ↓
Candidate Python ML pipelines
  ↓
Probability calibration
  ↓
Validation-only model + operating-threshold selection
  ↓
Freeze selected train-fitted model + validation-selected policy
  ↓
Single final holdout test evaluation
  ↓
Economic decision engine + capacity constraint
  ↓
Canonical JSON/CSV/model artifacts
  ↓
Streamlit pages
```

The final deliverable is Streamlit-only. The former React/Google-AI-Studio prototype remains preserved in the original user-supplied ZIP but is excluded from the corrected Streamlit submission package.

## Installation

Recommended Python: 3.11–3.13.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

## Reproduce the analysis

```bash
python run_pipeline.py
```

This regenerates the model, metrics, tables, figures, fairness diagnostics, explainability artifacts, threshold analysis, random-policy benchmark and weekly call list.

## Run tests

```bash
python -m pytest -q
```

## Launch Streamlit

```bash
streamlit run app.py
```

Pages:

1. Executive Overview
2. Model Performance
3. Retention Decision Engine
4. Scenario Analysis
5. Customer Explorer
6. Fairness Diagnostics
7. Score New Cohort
8. Model & Data Notes

## Important methodological controls

- Remaining missing numeric values are imputed **inside** the sklearn training pipeline; no dataset-wide median is learned before splitting.
- Model family, calibration choice and operating threshold are selected using the validation set, not the final test set.
- Model selection prioritizes expected net retention value under the defined capacity, with Brier score and PR-AUC as tie-breakers.
- The operating threshold is explicitly analyzed rather than silently defaulting to `0.50`.
- Break-even churn probabilities above 100% are preserved and interpreted as economically infeasible rather than clipped to 100%.
- Random outreach is benchmarked with repeated seeded simulations, not one arbitrary sample.
- Global explanations use model-agnostic permutation importance.
- Local customer explanations use model-derived feature perturbation relative to a training reference profile; they are not causal explanations.
- Fairness output is labelled as a group-performance diagnostic, not as proof of legal fairness.
- New operational cohorts can be scored without a `Churn` label.

## Economics

The baseline intervention model is conservative: contact cost plus offer cost is charged for every contacted customer. An optional expected-redemption cost mode is also supported in `RetentionEconomicsConfig`.

The underlying financial assumptions are scenario assumptions, not facts contained in the public Telco dataset.

## Current results

Do not copy results from this README. Read the current run directly from:

- `outputs/manifests/run_manifest.json`
- `outputs/metrics/model_metrics.json`
- `outputs/metrics/policy_metrics.json`

That design prevents documentation and dashboard metrics from drifting apart after retraining.
