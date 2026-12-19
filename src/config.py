"""Central configuration for the Customer Churn & Retention DSS."""
from dataclasses import dataclass
from typing import Optional

RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20
VALIDATION_SIZE: float = 0.20
BASELINE_DIAGNOSTIC_THRESHOLD: float = 0.50
CALIBRATION_METHOD: str = "sigmoid"
RANDOM_POLICY_SIMULATIONS: int = 1000

DEFAULT_CONTRIBUTION_MARGIN_RATE: float = 0.60
DEFAULT_RETENTION_SUCCESS_RATE: float = 0.25
DEFAULT_CONTACT_COST: float = 15.00
DEFAULT_RETENTION_OFFER_COST: float = 35.00
DEFAULT_MARGIN_HORIZON_MONTHS: int = 12
DEFAULT_WEEKLY_CONTACT_CAPACITY: int = 250
DEFAULT_WEEKLY_RETENTION_BUDGET: Optional[float] = None
DEFAULT_OFFER_COST_MODE: str = "conservative"  # conservative | expected_redemption
DEFAULT_OFFER_REDEMPTION_PROBABILITY: float = 1.0

RAW_DATA_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = "data/processed/cleaned_telco_churn.csv"
FINAL_MODEL_PATH = "models/final_pipeline.joblib"
MODEL_METADATA_PATH = "models/model_metadata.json"
RUN_MANIFEST_PATH = "outputs/manifests/run_manifest.json"

TARGET_COL = "Churn"
ID_COL = "customerID"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]
MODEL_FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

@dataclass(frozen=True)
class RetentionEconomicsConfig:
    contribution_margin_rate: float = DEFAULT_CONTRIBUTION_MARGIN_RATE
    retention_success_rate: float = DEFAULT_RETENTION_SUCCESS_RATE
    contact_cost: float = DEFAULT_CONTACT_COST
    retention_offer_cost: float = DEFAULT_RETENTION_OFFER_COST
    margin_horizon_months: int = DEFAULT_MARGIN_HORIZON_MONTHS
    weekly_contact_capacity: int = DEFAULT_WEEKLY_CONTACT_CAPACITY
    weekly_retention_budget: Optional[float] = DEFAULT_WEEKLY_RETENTION_BUDGET
    offer_cost_mode: str = DEFAULT_OFFER_COST_MODE
    offer_redemption_probability: float = DEFAULT_OFFER_REDEMPTION_PROBABILITY

    def __post_init__(self):
        if not 0 <= self.contribution_margin_rate <= 1:
            raise ValueError("contribution_margin_rate must be between 0 and 1")
        if not 0 <= self.retention_success_rate <= 1:
            raise ValueError("retention_success_rate must be between 0 and 1")
        if self.contact_cost < 0 or self.retention_offer_cost < 0:
            raise ValueError("contact and offer costs cannot be negative")
        if self.margin_horizon_months < 0:
            raise ValueError("margin_horizon_months cannot be negative")
        if self.weekly_contact_capacity < 0:
            raise ValueError("weekly_contact_capacity cannot be negative")
        if self.weekly_retention_budget is not None and self.weekly_retention_budget < 0:
            raise ValueError("weekly_retention_budget cannot be negative")
        if self.offer_cost_mode not in {"conservative", "expected_redemption"}:
            raise ValueError("offer_cost_mode must be 'conservative' or 'expected_redemption'")
        if not 0 <= self.offer_redemption_probability <= 1:
            raise ValueError("offer_redemption_probability must be between 0 and 1")

    @property
    def total_intervention_cost_per_contact(self) -> float:
        if self.offer_cost_mode == "expected_redemption":
            return self.contact_cost + self.offer_redemption_probability * self.retention_offer_cost
        return self.contact_cost + self.retention_offer_cost
