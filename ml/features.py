"""
Feature definitions and input normalization for churn training and inference.
Keep this file consistent between model training and API prediction.
"""

import pandas as pd

NUMERIC = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "late_payments",
    "avg_monthly_usage_gb",
]

CATEGORICAL = [
    "contract_type",
    "payment_method",
    "internet_service",
]

BOOLEAN = [
    "has_dependents",
    "paperless_billing",
]

FEATURES = NUMERIC + CATEGORICAL + BOOLEAN


def to_bool(value):
    """Convert common CSV/API boolean representations to a real boolean."""
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return bool(value)

    normalized = str(value).strip().lower()

    if normalized in {"true", "1", "yes", "y", "t"}:
        return True

    if normalized in {"false", "0", "no", "n", "f", ""}:
        return False

    raise ValueError(
        f"Invalid boolean value: {value!r}. "
        "Use true/false, yes/no, or 1/0."
    )


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Select and normalize model features in the exact order used for training.
    Extra columns such as customer_id and churn are intentionally ignored.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    missing = [column for column in FEATURES if column not in frame.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    x = frame.loc[:, FEATURES].copy()

    for column in NUMERIC:
        x[column] = pd.to_numeric(x[column], errors="coerce")

    for column in CATEGORICAL:
        x[column] = (
            x[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )

    for column in BOOLEAN:
        x[column] = x[column].map(to_bool).astype("int64")

    return x
