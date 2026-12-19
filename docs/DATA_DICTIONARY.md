# DATA DICTIONARY — TELCO CUSTOMER CHURN

## 1. Overview
- **Dataset Title:** Telco Customer Churn (IBM Watson sample dataset)
- **Source:** Kaggle `blastchar/telco-customer-churn` / IBM Developer Community
- **Record Count:** 7,043 customer accounts
- **Total Variables:** 21 (1 ID, 19 Features, 1 Target)
- **Target Variable:** `Churn` ('Yes' = 1, 'No' = 0)

---

## 2. Variable Definitions & Preprocessing Treatment

| Variable | Raw Data Type | Business Meaning | Modeling Role | Preprocessing & Imputation Treatment | Limitations & Data Caveats |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `customerID` | String | Unique alpha-numeric account identifier | Excluded from modeling | Retained strictly for reporting and weekly call-list lookup | Non-informative index |
| `gender` | Categorical | Customer gender (Male / Female) | Predictor | One-hot encoded (`gender_Male`) | Monitored for disparate impact |
| `SeniorCitizen` | Binary numeric | Whether customer is 65+ years old (1/0) | Predictor | Treated as categorical indicator | Binary self-reported age proxy |
| `Partner` | Categorical | Whether customer has a spouse/partner | Predictor | One-hot encoded (`Partner_Yes`) | Co-habitant proxy |
| `Dependents` | Categorical | Whether customer has children/dependents | Predictor | One-hot encoded (`Dependents_Yes`) | Household stability proxy |
| `tenure` | Integer | Number of months the customer has been with company | Predictor | Scaled via `StandardScaler` (median imputation) | Skewed at 1 month and 72 months |
| `PhoneService` | Categorical | Whether customer has home phone service | Predictor | One-hot encoded (`PhoneService_Yes`) | Core service tier |
| `MultipleLines` | Categorical | Multi-line phone service (No, Yes, No phone service) | Predictor | One-hot encoded | Redundant if No phone service |
| `InternetService` | Categorical | Internet access provider (DSL, Fiber optic, No) | Predictor | One-hot encoded | Strongest predictor of bill size & churn |
| `OnlineSecurity` | Categorical | Bundled online cybersecurity add-on | Predictor | One-hot encoded | Strong protective factor against churn |
| `OnlineBackup` | Categorical | Cloud data backup service add-on | Predictor | One-hot encoded | Value-added sticky feature |
| `DeviceProtection` | Categorical | Equipment warranty protection plan | Predictor | One-hot encoded | Value-added sticky feature |
| `TechSupport` | Categorical | Premium technical support helpline | Predictor | One-hot encoded | Significant protective retention factor |
| `StreamingTV` | Categorical | TV streaming add-on package | Predictor | One-hot encoded | High-bandwidth entertainment feature |
| `StreamingMovies` | Categorical | Movie streaming add-on package | Predictor | One-hot encoded | High-bandwidth entertainment feature |
| `Contract` | Categorical | Customer commitment term (Month-to-month, One year, Two year) | Predictor | One-hot encoded | High feature importance; month-to-month dominates churn |
| `PaperlessBilling` | Categorical | Electronic billing adoption (Yes, No) | Predictor | One-hot encoded | Correlated with online payment behavior |
| `PaymentMethod` | Categorical | Billing method (Electronic check, Mailed check, Bank transfer, Credit card) | Predictor | One-hot encoded | Electronic check shows highest churn rate |
| `MonthlyCharges` | Float | The amount charged to customer monthly (USD) | Predictor & Economic Input | Scaled via `StandardScaler`; used to calculate monthly margin | Revenue proxy, NOT profit |
| `TotalCharges` | String / Float | Total cumulative billings charged across tenure | Predictor | 11 whitespace blanks converted to `0.0` (tenure=0); scaled | Cumulative revenue |
| `Churn` | Categorical | Whether customer cancelled service within observation month (Yes / No) | Target | Mapped to binary indicator (`Churn_Binary`: 1 = Yes, 0 = No) | Single-period observational indicator |

---

## 3. Data Quality & Cleansing Audit Summary
- **Duplicate Records:** 0 duplicate rows across all 21 columns.
- **Duplicate Customer IDs:** 0 duplicate IDs found.
- **Missing / Blank Handling:**
  - `TotalCharges` contained exactly 11 blank whitespace values (`" "`).
  - Analysis confirmed that all 11 records have `tenure == 0`, meaning these are new customers who joined immediately before the billing period snapshot.
  - Value imputed to `0.0` without discarding records, avoiding selection bias against newly onboarded accounts.
