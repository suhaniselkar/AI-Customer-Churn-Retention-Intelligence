# AI Customer Churn Prediction & Retention Intelligence

A runnable portfolio application: Streamlit analytics dashboard, FastAPI scoring API, scikit-learn training pipeline, customer risk segmentation, transparent risk indicators, CSV scoring and downloadable results.

## Run on Windows
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python ml/train.py
```
Terminal 1:
```powershell
uvicorn backend.main:app --reload
```
Terminal 2:
```powershell
streamlit run app/dashboard.py
```
Dashboard: http://localhost:8501 | API docs: http://127.0.0.1:8000/docs

## Run on macOS/Linux
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python ml/train.py
uvicorn backend.main:app --reload
# second terminal
streamlit run app/dashboard.py
```

## Features
- Executive overview: customer count, historical churn, high-risk count, expected monthly revenue exposure
- Customer explorer with risk and contract filters
- CSV upload, validation through model features, scoring and CSV export
- FastAPI single and batch prediction endpoints
- Logistic Regression vs Random Forest comparison using stratified holdout ROC-AUC
- Model metrics saved as JSON; fitted pipeline saved with joblib
- Risk bands and practical retention action suggestions

## CSV input fields
`customer_id`, `tenure_months`, `monthly_charges`, `total_charges`, `contract_type`, `payment_method`, `internet_service`, `support_tickets`, `late_payments`, `avg_monthly_usage_gb`, `has_dependents`, `paperless_billing`. Add `churn` (0/1) only for training.

## API
- GET `/health`
- GET `/model/info`
- POST `/predict`
- POST `/predict/batch`

## Important
The included 1,400-row dataset is synthetic. Dashboard metrics are demonstration metrics, not real-world business results. Model reasons are transparent rule-based indicators, not causal explanations or SHAP values. This is a portfolio-ready runnable baseline, not a production-certified service. Before real customer use, add authentication, authorisation, database persistence, audit logs, encryption, data governance, time-based validation, calibration, fairness checks, drift monitoring, model versioning and controlled retention experiments.

## Development roadmap
1. Define churn label and prediction window with business stakeholders.
2. Audit data quality, missing values, class balance and leakage.
3. Explore churn by tenure, contract, billing, support and usage.
4. Build preprocessing and baseline models.
5. Evaluate ROC-AUC, precision, recall, F1 and confusion matrix.
6. Convert probability scores into risk bands.
7. Add customer-level reason indicators and retention playbooks.
8. Deploy API/dashboard and monitor outcomes.
9. Connect CRM/warehouse, campaign tracking and retraining for production.
