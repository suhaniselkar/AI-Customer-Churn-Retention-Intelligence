"""FastAPI application for Customer Churn Intelligence."""

from fastapi import FastAPI, HTTPException, status

from backend.schemas import CustomerInput, BatchInput
from backend.service import (
    load_model,
    load_metrics,
    score_records,
)


app = FastAPI(
    title="Customer Churn Intelligence API",
    description=(
        "Customer churn probability scoring, risk classification "
        "and retention guidance."
    ),
    version="2.1.0",
)


@app.get("/health", tags=["System"])
def health():
    return {
        "status": "ok",
        "service": "customer-churn-intelligence",
    }


@app.get("/model/info", tags=["Model"])
def model_info():
    try:
        return load_metrics()
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        ) from error


@app.post("/predict", tags=["Prediction"])
def predict(customer: CustomerInput):
    try:
        model = load_model()
        results = score_records(
            [customer.model_dump()],
            model=model,
        )
        return results[0]

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        ) from error


@app.post("/predict/explain", tags=["Prediction"])
def predict_explain(customer: CustomerInput):
    """
    Return a prediction plus transparent rule-based indicators.
    This endpoint does not calculate SHAP values.
    """
    try:
        model = load_model()
        results = score_records(
            [customer.model_dump()],
            model=model,
            include_explanations=True,
        )
        return results[0]

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        ) from error


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(payload: BatchInput):
    try:
        model = load_model()
        rows = [
            customer.model_dump()
            for customer in payload.customers
        ]

        predictions = score_records(
            rows,
            model=model,
        )

        return {
            "count": len(predictions),
            "predictions": predictions,
        }

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        ) from error
