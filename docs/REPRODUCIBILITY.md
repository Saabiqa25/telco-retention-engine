# Reproducibility

1. Create/activate a Python 3.11–3.13 virtual environment.
2. Install `requirements-lock.txt`.
3. Run `python run_pipeline.py`.
4. Run `python -m pytest -q`.
5. Run `streamlit run app.py`.

The pipeline records the raw dataset SHA-256, split sizes, selected model, operating threshold, environment versions, final metrics and artifact paths in `outputs/manifests/run_manifest.json`.

The serialized model was regenerated using the exact scikit-learn version recorded in `models/model_metadata.json`. If the environment is intentionally changed, rerun the pipeline to regenerate the persisted model rather than relying on cross-version pickle compatibility.
