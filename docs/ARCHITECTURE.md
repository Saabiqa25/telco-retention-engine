# Architecture

```text
RAW TELCO DATA
      │
      ▼
src/data_validation.py
      │ domain-safe cleaning only
      ▼
src/preprocessing.py
      │ 60/20/20 split + training-fitted preprocessing
      ▼
src/modeling.py + src/calibration.py
      │ validation model/calibration comparison
      ▼
src/decision_engine.py + src/economics.py
      │ validation operating-threshold selection
      ▼
FREEZE TRAIN-FITTED MODEL + VALIDATION-SELECTED POLICY
      │
      ▼
UNTOUCHED TEST EVALUATION
      │
      ├── metrics / tables / figures
      ├── fairness diagnostics
      ├── explainability artifacts
      ├── weekly call list
      └── model + run metadata
              │
              ▼
         STREAMLIT UI
```

The UI reads canonical artifacts and invokes the same Python decision engine for interactive scenario analysis and new-cohort scoring.
