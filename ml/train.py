"""
Train and compare churn classifiers.

Run from the project root:
    python -m ml.train

The decision threshold is selected using out-of-fold probabilities from the
training partition. The held-out test partition is not used to select it.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ml.features import (
    FEATURES,
    NUMERIC,
    CATEGORICAL,
    BOOLEAN,
    prepare_features,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customers.csv"
ARTIFACTS_PATH = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_PATH / "churn_pipeline.joblib"
METRICS_PATH = ARTIFACTS_PATH / "model_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.22
CV_SPLITS = 5


def preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    # features.py converts these fields to int64 values (0/1).
    boolean_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL),
        ("boolean", boolean_pipeline, BOOLEAN),
    ])


def build_pipeline(estimator):
    return Pipeline([
        ("preprocessor", preprocessor()),
        ("classifier", estimator),
    ])


def choose_threshold(y_true, probabilities):
    """Choose an F1-oriented threshold from training OOF predictions."""
    best_threshold = 0.50
    best_f1 = -1.0
    best_recall = -1.0

    for threshold in np.arange(0.20, 0.81, 0.01):
        predictions = (probabilities >= threshold).astype(int)

        current_f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )
        current_recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        if (
            current_f1 > best_f1
            or (
                np.isclose(current_f1, best_f1)
                and current_recall > best_recall
            )
        ):
            best_f1 = float(current_f1)
            best_recall = float(current_recall)
            best_threshold = float(threshold)

    return round(best_threshold, 2)


def evaluate_model(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "roc_auc": round(
            float(roc_auc_score(y_true, probabilities)), 4
        ),
        "accuracy": round(
            float(accuracy_score(y_true, predictions)), 4
        ),
        "precision": round(
            float(precision_score(
                y_true, predictions, zero_division=0
            )), 4
        ),
        "recall": round(
            float(recall_score(
                y_true, predictions, zero_division=0
            )), 4
        ),
        "f1": round(
            float(f1_score(
                y_true, predictions, zero_division=0
            )), 4
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).tolist(),
        "threshold": round(float(threshold), 2),
    }


def load_training_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    frame = pd.read_csv(DATA_PATH)

    if frame.empty:
        raise ValueError("The customer dataset is empty.")

    if "churn" not in frame.columns:
        raise ValueError(
            "Dataset must contain a 'churn' target column."
        )

    target = pd.to_numeric(
        frame["churn"],
        errors="coerce",
    )

    if target.isna().any():
        raise ValueError(
            "The churn target contains missing or non-numeric values."
        )

    target = target.astype(int)

    if not set(target.unique()).issubset({0, 1}):
        raise ValueError(
            "The churn target must contain only 0 and 1."
        )

    if target.nunique() != 2:
        raise ValueError(
            "Training requires both churn classes (0 and 1)."
        )

    if target.value_counts().min() < CV_SPLITS:
        raise ValueError(
            f"Each class needs at least {CV_SPLITS} rows "
            "for stratified cross-validation."
        )

    features = prepare_features(frame)

    return features, target


def train_models():
    print("\n" + "=" * 60)
    print(" CUSTOMER CHURN PREDICTION - MODEL TRAINING")
    print("=" * 60)

    X, y = load_training_data()

    print(f"\nDataset loaded: ({len(X)}, {len(FEATURES) + 1})")
    print("\nFeature preparation completed.")
    print(f"Total features: {len(FEATURES)}")
    print(f"Churn distribution:\n{y.value_counts().sort_index()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nTraining and testing split completed.")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    candidate_results = {}
    trained_models = {}
    cv_summaries = {}

    for model_name, estimator in models.items():
        print("\n" + "-" * 60)
        print(f"Evaluating: {model_name}")

        pipeline = build_pipeline(estimator)

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "accuracy": "accuracy",
                "f1": "f1",
            },
            n_jobs=1,
            return_train_score=False,
        )

        oof_probabilities = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        threshold = choose_threshold(
            y_train.to_numpy(),
            oof_probabilities,
        )

        pipeline.fit(X_train, y_train)

        test_probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_model(
            y_test,
            test_probabilities,
            threshold,
        )

        candidate_results[model_name] = metrics
        trained_models[model_name] = pipeline

        cv_summaries[model_name] = {
            "folds": CV_SPLITS,
            "roc_auc_mean": round(
                float(np.mean(cv_scores["test_roc_auc"])), 4
            ),
            "roc_auc_std": round(
                float(np.std(cv_scores["test_roc_auc"])), 4
            ),
            "accuracy_mean": round(
                float(np.mean(cv_scores["test_accuracy"])), 4
            ),
            "f1_mean": round(
                float(np.mean(cv_scores["test_f1"])), 4
            ),
            "oof_f1_at_selected_threshold": round(
                float(f1_score(
                    y_train,
                    (oof_probabilities >= threshold).astype(int),
                    zero_division=0,
                )), 4
            ),
        }

        print(
            f"CV ROC-AUC: "
            f"{cv_summaries[model_name]['roc_auc_mean']:.4f}"
        )
        print(
            f"CV ROC-AUC STD: "
            f"{cv_summaries[model_name]['roc_auc_std']:.4f}"
        )
        print(f"Selected threshold: {threshold:.2f}")
        print(f"Holdout ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1']:.4f}")

    best_model_name = max(
        cv_summaries,
        key=lambda name: cv_summaries[name]["roc_auc_mean"],
    )

    best_model = trained_models[best_model_name]
    best_metrics = candidate_results[best_model_name]

    print("\n" + "=" * 60)
    print(f"SELECTED MODEL: {best_model_name}")
    print(
        "CV ROC-AUC: "
        f"{cv_summaries[best_model_name]['roc_auc_mean']:.4f}"
    )
    print(f"THRESHOLD: {best_metrics['threshold']:.2f}")
    print("=" * 60)

    ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "model_name": best_model_name,
        "selection_metric": "cross_validation_roc_auc_mean",
        "training_rows": int(len(X_train)),
        "holdout_rows": int(len(X_test)),
        "feature_count": int(len(FEATURES)),
        "features": FEATURES,
        "threshold": best_metrics["threshold"],
        "metrics": best_metrics,
        "all_candidates": candidate_results,
        "cross_validation": cv_summaries,
        "validation": {
            "strategy": "StratifiedKFold",
            "folds": CV_SPLITS,
            "random_state": RANDOM_STATE,
            "holdout_fraction": TEST_SIZE,
            "threshold_selection": (
                "Out-of-fold training probabilities; "
                "holdout not used"
            ),
        },
        "data_note": (
            "Interpret metrics in the context of the dataset source. "
            "Synthetic demonstration data does not establish real-world "
            "business performance."
        ),
    }

    METRICS_PATH.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\nModel saved successfully!")
    print(f"Model path: {MODEL_PATH}")
    print(f"Metrics path: {METRICS_PATH}")
    print("\nTRAINING COMPLETED SUCCESSFULLY!")


def main():
    train_models()


if __name__ == "__main__":
    main()
