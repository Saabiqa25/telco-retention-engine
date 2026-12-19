# Implementation Methodology

## 1. Data governance

The raw Telco file is preserved unchanged. `clean_and_validate` applies only deterministic/domain-safe cleaning before splitting. The known `TotalCharges` blank values associated with `tenure == 0` are set to zero. Any other missing numeric values remain `NaN` and are handled by the sklearn pipeline's training-fitted imputer.

## 2. Split governance

A stratified 60% train / 20% validation / 20% test split is created using the central random seed. Customer identifiers for each split are exported to `outputs/manifests/` for reconciliation.

- Train: model fitting and calibration fitting.
- Validation: calibration choice, model comparison, business-value comparison and operating-threshold selection.
- Test: final holdout evaluation after the above choices are frozen.

## 3. Model development

Candidate model definitions live in `src/modeling.py`. Every candidate is wrapped in a sklearn `Pipeline` containing the same `ColumnTransformer`, so imputation, scaling and one-hot encoding are learned inside the training process.

Each candidate is assessed both uncalibrated and with cross-validated sigmoid calibration. The calibrated form is retained only when its validation Brier score is no worse than the uncalibrated form.

## 4. Decision-oriented selection

For each candidate, the validation cohort is passed through the economic decision engine. The operating threshold is evaluated across a threshold grid. Candidate ranking is:

1. highest validation expected net retention value;
2. lower Brier score as first tie-breaker;
3. higher PR-AUC as second tie-breaker.

The exact current comparison is generated in `outputs/tables/model_comparison.csv`.

## 5. Final model

After model family, calibration choice and operating threshold are frozen on the validation process, the exact selected train-fitted model is evaluated once on the untouched test set. It is not refit on validation before holdout evaluation, so the validated probability/threshold relationship is preserved.

## 6. Retention economics

The central economics implementation is `src/economics.py`. The default conservative cost model charges contact cost plus offer cost per contacted customer. Expected retained margin is based on calibrated churn probability, contribution-margin horizon and the assumed retention-success rate.

Break-even success rate and break-even churn probability are calculated explicitly. Values above 100% are preserved to signal economic infeasibility.

## 7. Operational decision

`src/decision_engine.py` applies the validation-selected minimum churn probability, filters for positive expected net value, ranks remaining customers by expected net retention value, and enforces capacity/budget limits.

## 8. Explainability

Global importance uses permutation importance against the final prediction function. Local explanations use one-feature-at-a-time model perturbation relative to a reference profile derived from the development data. These are predictive explanations, not causal treatment-effect estimates.

## 9. Group diagnostics

`src/fairness.py` reports selection rate, average predicted risk and labelled performance metrics for `gender` and `SeniorCitizen`. The outputs are descriptive monitoring diagnostics and do not make legal or causal fairness claims.

## 10. Operational scoring

The Streamlit new-cohort page accepts a CSV without `Churn`, validates schema, scores churn probability through the persisted model, applies the central economics/decision engine, and produces downloadable scored data and a capacity-constrained call list.
