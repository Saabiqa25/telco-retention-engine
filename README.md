# Telco retention decision engine

Turns churn scores into a weekly call list that maximises expected net value under a fixed contact budget.

![Expected net value by retention policy](outputs/figures/policy_comparison.png)

## Problem

A churn score alone doesn't tell a retention team whom to call. With capacity for 250 contacts a week, the question is which customers are worth an offer once contact cost, offer cost and the chance the offer works are all counted.

## Approach

- **Data:** the public [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset (about 7,000 customers), audited and cleaned with leakage-safe preprocessing.
- **Model:** calibrated logistic regression, chosen on *validation expected net value* rather than accuracy alone.
- **Economics:** each customer is valued as churn probability × 12-month margin × retention success rate, minus contact and offer cost. Customers are ranked and cut at weekly capacity.
- **Benchmarking:** four targeting policies compared against repeated random outreach.
- **App:** an 8-page Streamlit decision-support app (executive view, model performance, decision engine, scenario analysis, customer explorer, group diagnostics, new-cohort scoring, model notes) with a pytest suite.

## Results (test set)

| Metric | Value |
|---|---|
| ROC-AUC | 0.842 |
| Lift in the top 250 contacts | 2.59× |
| Expected net value for the test week, economic policy | $13,278 vs −$3,309 for random outreach |

Net value figures depend on the cost and margin assumptions in [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md); the Scenario Analysis page lets you change them.

![Lift curve](outputs/figures/lift_curve.png)

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py        # rebuilds processed data, model, metrics and predictions
streamlit run app.py
pytest                        # runs the test suite
```

## Repository layout

```
app.py, pages/        Streamlit app
src/                  preprocessing, modelling, calibration, economics, decision engine, fairness, explainability
run_pipeline.py       end-to-end pipeline that writes everything in outputs/ and models/
notebooks/            audit/EDA, modelling, policy evaluation, final validation
tests/                pytest suite
docs/                 methodology, assumptions, data dictionary, decision logic
outputs/              figures, metrics and tables from the last run
```

## My role

Group project (4 people) for an AI and decision-making module. I did the entire build: the Python decision engine and economics model, the 8-page Streamlit app and its tests, and wrote the solution implementation section of the report.
