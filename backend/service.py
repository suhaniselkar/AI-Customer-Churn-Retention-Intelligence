"""
Model loading, churn scoring, risk classification and retention guidance.

The risk reasons returned here are transparent rule-based indicators.
They are not SHAP values and must not be interpreted as causal explanations.
"""

from pathlib import Path
import json
from typing import Any

import joblib
import pandas as pd

from ml.features import prepare_features


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "churn_pipeline.joblib"
METRICS_PATH = ROOT / "artifacts" / "model_metrics.json"

DEFAULT_THRESHOLD = 0.50


def load_model():
    """Load the trained preprocessing + classifier pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run `python -m ml.train` from the project root first."
        )

    try:
        return joblib.load(MODEL_PATH)
    except Exception as error:
        raise RuntimeError(
            f"Could not load the trained model: {error}"
        ) from error


def load_metrics() -> dict[str, Any]:
    """Read model metadata produced by ml/train.py."""
    if not METRICS_PATH.exists():
        return {"status": "not trained"}

    try:
        with METRICS_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read model metrics: {error}"
        ) from error

    if not isinstance(data, dict):
        raise RuntimeError("Model metrics file must contain a JSON object.")

    return data


def find_threshold(data: Any):
    """Find the saved decision threshold in the model metadata."""
    if isinstance(data, dict):
        for key in (
            "threshold",
            "selected_threshold",
            "decision_threshold",
            "optimal_threshold",
            "best_threshold",
        ):
            if key in data:
                try:
                    value = float(data[key])
                    if 0.0 <= value <= 1.0:
                        return value
                except (TypeError, ValueError):
                    pass

        for value in data.values():
            found = find_threshold(value)
            if found is not None:
                return found

    elif isinstance(data, list):
        for value in data:
            found = find_threshold(value)
            if found is not None:
                return found

    return None


def load_threshold() -> float:
    metrics = load_metrics()
    threshold = find_threshold(metrics)

    if threshold is not None:
        return float(threshold)

    return DEFAULT_THRESHOLD


def risk_band(probability: float) -> str:
    """Business-facing risk band; independent of the binary decision threshold."""
    if probability >= 0.75:
        return "Critical"
    if probability >= 0.55:
        return "High"
    if probability >= 0.30:
        return "Medium"
    return "Low"


def reasons(customer: dict[str, Any]) -> list[str]:
    """
    Return readable rule-based indicators from the available customer fields.
    These are not causal explanations of the model prediction.
    """
    risk_reasons = []

    if customer.get("contract_type") == "Month-to-month":
        risk_reasons.append("Month-to-month contract")

    if float(customer.get("tenure_months", 0) or 0) < 12:
        risk_reasons.append("Short customer tenure")

    if int(customer.get("support_tickets", 0) or 0) >= 3:
        risk_reasons.append("Several support tickets")

    if int(customer.get("late_payments", 0) or 0) >= 2:
        risk_reasons.append("Repeated late payments")

    if float(customer.get("monthly_charges", 0) or 0) >= 75:
        risk_reasons.append("Higher monthly charges")

    if customer.get("payment_method") == "Electronic check":
        risk_reasons.append("Electronic check payment")

    if not risk_reasons:
        risk_reasons.append(
            "No prominent indicator in the available fields"
        )

    return risk_reasons[:4]


def action(band: str) -> str:
    recommendations = {
        "Critical": (
            "Priority outreach: assign an account specialist and "
            "review a tailored save offer."
        ),
        "High": (
            "Proactive contact: resolve service issues and review plan fit."
        ),
        "Medium": (
            "Engagement check-in: share relevant plan options and monitor usage."
        ),
        "Low": (
            "Standard care: maintain service quality and routine engagement."
        ),
    }
    return recommendations[band]


def score_records(
    records: list[dict[str, Any]],
    model=None,
    include_explanations: bool = False,
) -> list[dict[str, Any]]:
    """Score one or more customer records using the saved ML pipeline."""
    if not records:
        return []

    if model is None:
        model = load_model()

    frame = pd.DataFrame(records)
    features = prepare_features(frame)

    if not hasattr(model, "predict_proba"):
        raise RuntimeError(
            "The loaded model does not support probability predictions."
        )

    probabilities = model.predict_proba(features)[:, 1]
    threshold = load_threshold()

    results = []

    for customer, probability in zip(records, probabilities):
        probability = float(probability)
        band = risk_band(probability)
        customer_reasons = reasons(customer)
        monthly_revenue = float(
            customer.get("monthly_charges", 0) or 0
        )

        result = {
            "customer_id": customer.get("customer_id", "UNKNOWN"),
            "churn_probability": round(probability, 4),
            "predicted_churn": bool(probability >= threshold),
            "decision_threshold": round(threshold, 4),
            "risk_band": band,
            "risk_reasons": customer_reasons,
            "recommended_action": action(band),
            "monthly_revenue_at_risk": round(
                monthly_revenue * probability, 2
            ),
        }

        if include_explanations:
            result["explanation_type"] = "rule_based_indicators"
            result["explanation_note"] = (
                "These are rule-based indicators from customer fields. "
                "They are not SHAP values and do not establish causation."
            )

        results.append(result)

    return results
