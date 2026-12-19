"""Candidate model definitions and pipeline construction."""
from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_SEED
from src.preprocessing import create_preprocessor


def get_candidate_models() -> Dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced", random_state=RANDOM_SEED, solver="lbfgs"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=RANDOM_SEED),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=5, min_samples_leaf=20, random_state=RANDOM_SEED),
    }


def build_model_pipeline(classifier: Any) -> Pipeline:
    return Pipeline([("preprocessor", create_preprocessor()), ("classifier", classifier)])
