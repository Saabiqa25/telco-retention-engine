# Technical Test Report

## Latest controlled build test

Command executed:

```bash
python -m pytest -q
```

Result:

- **31 passed**
- **0 failed**
- **0 skipped**

The full analytical pipeline was also executed successfully with:

```bash
python run_pipeline.py
```

The persisted model reloads successfully in the analytical build environment and canonical call-list totals reconcile to `outputs/metrics/policy_metrics.json`.

## Streamlit runtime note

The build container used for this remediation does not include the `streamlit` package and has no internet package access, so a live `streamlit run app.py` server smoke test could not be executed in this environment. All Streamlit Python files were syntax-compiled successfully using `python -m compileall`.

On a normal connected environment, install `requirements-lock.txt` and run:

```bash
streamlit run app.py
```
